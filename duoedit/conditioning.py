"""Conditioning inputs of the model, built from an edit.

* the source video, complete and untouched;
* the erasure mask: what is erased from the source;
* the box video: the box trajectories of the new subjects, each drawn as a
  filled box in its subject-ID colour;
* the appearance canvas and the identity canvas: what the new subjects look
  like, and which box trajectory each of them belongs to.
"""

import os
import warnings
from dataclasses import dataclass
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from videox_fun.utils.utils import calculate_dimensions

from .canvas import box_anchors, compose_canvases, load_reference
from .palette import assign_subject_colors, palette_uint8
from .prompts import build_prompt
from .spec import EditJob, InputWarning

DEFAULT_SEED = 42
DEFAULT_COLOR_SEED = 1234
MODEL_FPS = 16

Box = Sequence[float]  # [x0, y0, x1, y1]


@dataclass
class Conditioning:
    """Everything the model needs for one edit, at the generation resolution."""

    name: str
    width: int
    height: int
    num_frames: int
    source_video: torch.Tensor  # (1, 3, F, H, W) float32 in [0, 1]
    box_video: torch.Tensor  # (1, 3, F, H, W) float32 in [0, 1]; zeros without box trajectories
    erasure_mask: np.ndarray  # (F, H, W) uint8, 1 = erase / regenerate
    appearance_canvas: np.ndarray  # (H, W, 3) uint8 RGB
    identity_canvas: np.ndarray  # (H, W, 3) uint8 RGB
    prompt: str
    seed: int  # noise and canvas layout
    color_seed: int  # subject-ID colour assignment


class MaskFrames:
    """Per-frame binary masks of one subject.

    Reads either a directory of PNG frames named by frame index (``00012.png``
    is frame 12; a frame without a file has no mask) or a mask video. A pixel
    brighter than 127 belongs to the subject.
    """

    def __init__(self, path: str):
        self.path = path
        self.max_value = 0
        self.used = False
        self._files: Optional[Dict[int, str]] = None
        if os.path.isdir(path):
            self._files = {}
            for name in os.listdir(path):
                stem, ext = os.path.splitext(name)
                if ext.lower() != ".png" or not (stem.isascii() and stem.isdigit()):
                    continue
                if int(stem) in self._files:
                    raise ValueError(f"{path}: frame {int(stem)} has more than one mask file")
                self._files[int(stem)] = os.path.join(path, name)
        else:
            self._open_video()

    def _open_video(self) -> None:
        self._capture = cv2.VideoCapture(self.path)
        self._position = 0
        if not self._capture.isOpened():
            raise ValueError(f"cannot read mask video {self.path}")

    def read(self, frame: int) -> Optional[np.ndarray]:
        """The (h, w) bool mask of ``frame``, or None if there is none."""
        if self._files is not None:
            path = self._files.get(frame)
            if path is None:
                return None
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"cannot read mask frame {path}")
            self.max_value = max(self.max_value, int(image.max()))
            return image > 127
        if frame < self._position:
            self._capture.release()
            self._open_video()
        while self._position < frame:
            if not self._capture.grab():
                return None
            self._position += 1
        ok, image = self._capture.read()
        if not ok:
            return None
        self._position += 1
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.max_value = max(self.max_value, int(image.max()))
        return image > 127

    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        """``(frame index, mask)`` for every frame that has a mask, in order."""
        if self._files is not None:
            for frame in sorted(self._files):
                yield frame, self.read(frame)
            return
        frame = 0
        while True:
            mask = self.read(frame)
            if mask is None:
                return
            yield frame, mask
            frame += 1


def boxes_from_masks(
    masks: MaskFrames, frame_wh: Optional[Tuple[int, int]] = None, padding: float = 0.0
) -> Dict[int, List[float]]:
    """Box trajectory that tightly encloses a subject's mask in every frame.

    Args:
        masks: the subject's per-frame masks.
        frame_wh: (width, height) of the video the boxes are for. Masks of a
            different resolution are scaled to it; None keeps mask pixels.
        padding: margin added on every side, in output pixels, clipped to the frame.

    Returns:
        ``{frame index: [x0, y0, x1, y1]}`` for the frames with a non-empty mask.
    """
    boxes: Dict[int, List[float]] = {}
    for frame, mask in masks:
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        if rows.size == 0:
            continue
        mask_h, mask_w = mask.shape
        frame_w, frame_h = frame_wh if frame_wh is not None else (mask_w, mask_h)
        sx, sy = frame_w / float(mask_w), frame_h / float(mask_h)
        boxes[frame] = [
            max(0.0, float(cols[0]) * sx - padding),
            max(0.0, float(rows[0]) * sy - padding),
            min(float(frame_w), float(cols[-1] + 1) * sx + padding),
            min(float(frame_h), float(rows[-1] + 1) * sy + padding),
        ]
    return boxes


def _scale_box(box: Box, sx: float, sy: float, out_w: int, out_h: int) -> Optional[Tuple[int, int, int, int]]:
    """Source-pixel box -> integer pixel rectangle on the output grid (None if empty)."""
    x0, y0, x1, y1 = box
    x0, y0 = max(0, int(round(x0 * sx))), max(0, int(round(y0 * sy)))
    x1, y1 = min(out_w, int(round(x1 * sx))), min(out_h, int(round(y1 * sy)))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def render_box_video(
    boxes_by_frame: Sequence[Mapping[int, Box]],
    colors: Mapping[int, np.ndarray],
    out_hw: Tuple[int, int],
    src_wh: Tuple[int, int],
) -> np.ndarray:
    """Draw the box trajectories as filled, subject-coloured boxes, largest first.

    Args:
        boxes_by_frame: one ``{subject id: [x0, y0, x1, y1]}`` per output frame,
            in source-video pixels; a subject absent from a frame has no entry.
        colors: ``{subject id: (3,) uint8 RGB}``.
        out_hw: (height, width) of the output grid.
        src_wh: (width, height) of the source video the boxes refer to.

    Returns:
        (F, H, W, 3) uint8 RGB with a black background.
    """
    out_h, out_w = out_hw
    src_w, src_h = src_wh
    sx, sy = out_w / float(src_w), out_h / float(src_h)
    video = np.zeros((len(boxes_by_frame), out_h, out_w, 3), dtype=np.uint8)
    for f, frame_boxes in enumerate(boxes_by_frame):
        rects = []
        for subject_id, box in frame_boxes.items():
            rect = _scale_box(box, sx, sy, out_w, out_h)
            if rect is None:
                continue
            x0, y0, x1, y1 = rect
            rects.append(((x1 - x0) * (y1 - y0), rect, colors[int(subject_id)]))
        for _, (x0, y0, x1, y1), color in sorted(rects, key=lambda r: -r[0]):
            video[f, y0:y1, x0:x1] = color
    return video


def build_erasure_mask(
    masks: Sequence[MaskFrames], num_frames: int, out_hw: Tuple[int, int], dilate_px: int
) -> np.ndarray:
    """Union of the erasure masks, per frame; each non-empty frame is dilated by ``dilate_px``.

    Args:
        masks: the erasure masks, at any resolution.
        num_frames: number of output frames.
        out_hw: (height, width) of the output grid.
        dilate_px: dilation radius in output pixels (0 disables).

    Returns:
        (F, H, W) uint8, 1 = erase.
    """
    out_h, out_w = out_hw
    erasure = np.zeros((num_frames, out_h, out_w), dtype=np.uint8)
    for f in range(num_frames):
        for frames in masks:
            mask = frames.read(f)
            if mask is not None and mask.any():
                resized = cv2.resize(mask.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST) > 0
                erasure[f][resized] = 1
                frames.used = True
        if dilate_px > 0 and erasure[f].any():
            kernel = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8)
            erasure[f] = cv2.dilate(erasure[f], kernel, iterations=1)
    return erasure


def read_source_video(path: str, num_frames: int, width: int, height: int) -> torch.Tensor:
    """The first ``num_frames`` frames of a video, resized to the output grid.

    Returns:
        (1, 3, F, H, W) float32 in [0, 1]; F is smaller than ``num_frames`` when
        the file ends early.
    """
    capture = cv2.VideoCapture(path)
    frames = []
    while len(frames) < num_frames:
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.resize(frame, (width, height))
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise ValueError(
            f"{path}: no frame could be decoded (a codec OpenCV cannot read, or a damaged file); "
            f"re-encode the video, e.g. ffmpeg -i input.mp4 -c:v libx264 -pix_fmt yuv420p output.mp4"
        )
    return torch.from_numpy(np.array(frames)).permute([3, 0, 1, 2]).unsqueeze(0) / 255


def build_conditioning(
    job: EditJob,
    sample_size: int = 960,
    num_frames: int = 81,
    seed: Optional[int] = None,
    color_seed: Optional[int] = None,
    mask_dilate_px: int = 4,
    temporal_compression_ratio: int = 4,
) -> Conditioning:
    """Turn an edit into the model's conditioning inputs.

    Args:
        job: the validated edit.
        sample_size: the output has about ``sample_size ** 2`` pixels, with the
            source video's aspect ratio and sides rounded to multiples of 32.
        num_frames: number of frames to generate; snapped down to ``4k + 1`` and
            to what the source video provides.
        seed: noise and canvas-layout seed; overrides the job's, default 42.
        color_seed: subject-ID colour seed; overrides the job's, default 1234.
        mask_dilate_px: dilation of the erasure mask in output pixels.
        temporal_compression_ratio: temporal stride of the video autoencoder.
    """
    if num_frames < 1:
        raise ValueError(f"num_frames must be at least 1, got {num_frames}")

    capture = cv2.VideoCapture(job.source)
    src_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    available = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if src_w == 0 or src_h == 0:
        raise ValueError(f"cannot read source video {job.source} (a codec OpenCV cannot read, or a damaged file)")
    if src_fps > 0 and abs(src_fps - MODEL_FPS) > 0.5:
        warnings.warn(
            f"{job.name}: the source video has {src_fps:.2f} fps but the model works at {MODEL_FPS} fps. Frames "
            f"are used as they are, so the edit covers less time and plays at another speed; convert the "
            f"video first (ffmpeg -i input.mp4 -vf fps={MODEL_FPS} output.mp4) and annotate the converted file",
            InputWarning,
            stacklevel=2,
        )
    tcr = temporal_compression_ratio
    frames = ((num_frames - 1) // tcr) * tcr + 1
    if 0 < available < frames:
        frames = ((available - 1) // tcr) * tcr + 1
    width, height = calculate_dimensions(sample_size**2, src_w / src_h)

    source_video = read_source_video(job.source, frames, width, height)
    if source_video.shape[2] != frames:
        raise ValueError(
            f"{job.source}: expected {frames} frames but only {source_video.shape[2]} could be decoded; "
            f"re-encode the video or lower num_frames"
        )

    if seed is None:
        seed = job.seed if job.seed is not None else DEFAULT_SEED
    if color_seed is None:
        color_seed = job.color_seed if job.color_seed is not None else DEFAULT_COLOR_SEED

    subject_ids = list(range(len(job.subjects)))
    colors = assign_subject_colors(subject_ids, palette_uint8(), np.random.default_rng(color_seed))

    boxes: Dict[int, Mapping[int, Box]] = {}
    for subject_id, subject in enumerate(job.subjects):
        if subject.boxes_mask is None:
            boxes[subject_id] = subject.boxes
        else:
            boxes[subject_id] = boxes_from_masks(MaskFrames(subject.boxes_mask), frame_wh=(src_w, src_h))
    boxes_by_frame = [{i: boxes[i][f] for i in subject_ids if f in boxes[i]} for f in range(frames)]
    box_video = render_box_video(boxes_by_frame, colors, out_hw=(height, width), src_wh=(src_w, src_h))
    box_video = torch.from_numpy(box_video).permute(3, 0, 1, 2).contiguous().float().unsqueeze(0) / 255.0

    masks = [MaskFrames(path) for path in job.masks]
    erasure_mask = build_erasure_mask(masks, frames, out_hw=(height, width), dilate_px=mask_dilate_px)

    sx, sy = width / float(src_w), height / float(src_h)
    for subject_id in subject_ids:
        in_window = [frame_boxes[subject_id] for frame_boxes in boxes_by_frame if subject_id in frame_boxes]
        if not in_window:
            warnings.warn(
                f"{job.name}: new subject {subject_id} has no box within the {frames}-frame window, "
                f"so the model is not told where to place it",
                InputWarning,
                stacklevel=2,
            )
        elif all(_scale_box(box, sx, sy, width, height) is None for box in in_window):
            warnings.warn(
                f"{job.name}: none of the boxes of new subject {subject_id} covers a pixel of the "
                f"{src_w}x{src_h} source video, so the model is not told where to place it; boxes are "
                f"[x0, y0, x1, y1] in pixels of the source video",
                InputWarning,
                stacklevel=2,
            )
    for frames_of_mask in masks:
        if frames_of_mask.used:
            continue
        if 0 < frames_of_mask.max_value <= 127:
            raise ValueError(
                f"the mask frames in {frames_of_mask.path} have no pixel brighter than 127 (the brightest is "
                f"{frames_of_mask.max_value}). Masks must be black and white with the region to erase at 255; "
                f"multiply 0/1 masks by 255 and convert palette PNGs to plain black-and-white images"
            )
        warnings.warn(
            f"{job.name}: the erasure mask {frames_of_mask.path} is empty within the {frames}-frame window: "
            f"nothing is erased for it",
            InputWarning,
            stacklevel=2,
        )

    references = [load_reference(i, s.reference, s.reference_mask) for i, s in enumerate(job.subjects)]
    appearance_canvas, identity_canvas = compose_canvases(
        references, colors, box_anchors(boxes), (height, width), np.random.default_rng(seed)
    )

    return Conditioning(
        name=job.name,
        width=width,
        height=height,
        num_frames=frames,
        source_video=source_video,
        box_video=box_video,
        erasure_mask=erasure_mask,
        appearance_canvas=appearance_canvas,
        identity_canvas=identity_canvas,
        prompt=build_prompt(job.prompt, erase_only=not job.subjects),
        seed=seed,
        color_seed=color_seed,
    )


def grid_frames(cond: Conditioning, result: Optional[torch.Tensor] = None) -> Iterator[np.ndarray]:
    """Frames of a 2 x 4 overview of the conditioning inputs (and the result).

    Row 1: appearance canvas | box video | identity canvas | erasure mask.
    Row 2: source video | result (black if None) | black | black.

    Yields:
        (2H, 4W, 3) uint8 RGB, one per frame.
    """
    if result is not None and result.shape != cond.source_video.shape:
        raise ValueError(
            f"result has shape {tuple(result.shape)}, expected {tuple(cond.source_video.shape)} like the source video"
        )

    def frame_of(video: torch.Tensor, f: int) -> np.ndarray:
        return (video[0, :, f].permute(1, 2, 0) * 255).numpy().astype(np.uint8)

    blank = np.zeros((cond.height, cond.width, 3), dtype=np.uint8)
    for f in range(cond.num_frames):
        mask = np.repeat(cond.erasure_mask[f][..., None] * 255, 3, axis=2).astype(np.uint8)
        top = [cond.appearance_canvas, frame_of(cond.box_video, f), cond.identity_canvas, mask]
        bottom = [frame_of(cond.source_video, f), blank if result is None else frame_of(result, f), blank, blank]
        yield np.concatenate([np.concatenate(top, axis=1), np.concatenate(bottom, axis=1)], axis=0)
