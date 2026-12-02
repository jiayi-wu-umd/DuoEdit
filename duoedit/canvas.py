"""The appearance canvas and the identity canvas.

All appearance references of an edit are packed into one image, the appearance
canvas. The identity canvas has the same layout and paints each reference's
silhouette with its subject-ID colour. Both have a black background.
"""

from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

PACK_GAMMA = 0.6
PACK_MIN_REL = 0.35
PACK_MIN_COVER = 0.75
PACK_JITTER = (0.85, 1.18)
PACK_TILE_PAD = 8
_PACK_GAMMA_LADDER = (1.0, 0.8, 0.62, 0.48, 0.36, 0.26, 0.17, 0.08, 0.0)
_PACK_K_LO, _PACK_K_HI, _PACK_K_ITERS = 1.0, 4096.0, 18

Slot = Tuple[int, int, int, int]  # (y0, x0, height, width) of a tile on the canvas


class Reference(NamedTuple):
    """An appearance reference cropped to its silhouette's bounding box."""

    subject_id: int
    rgb: np.ndarray  # (h, w, 3) uint8 RGB
    alpha: np.ndarray  # (h, w) bool silhouette


def load_reference(subject_id: int, image_path: str, mask_path: Optional[str] = None) -> Reference:
    """Read an appearance reference and crop it to its silhouette.

    The silhouette is the non-black region of ``mask_path`` or, without a mask
    file, the non-transparent region of the image's alpha channel.
    """
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"subject {subject_id}: cannot read reference image {image_path}")
    if mask_path is not None:
        mask = cv2.imread(mask_path, cv2.IMREAD_COLOR)
        if mask is None:
            raise ValueError(f"subject {subject_id}: cannot read reference mask {mask_path}")
        if mask.shape != bgr.shape:
            raise ValueError(
                f"subject {subject_id}: reference mask is {mask.shape[1]}x{mask.shape[0]} but the "
                f"reference image is {bgr.shape[1]}x{bgr.shape[0]}; they must have the same size"
            )
        foreground = mask.sum(axis=-1) > 0
    else:
        raw = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3 or raw.shape[2] != 4 or raw.shape[:2] != bgr.shape[:2]:
            raise ValueError(
                f"subject {subject_id}: reference image {image_path} has no alpha channel; "
                f"provide its silhouette as 'reference_mask'"
            )
        foreground = raw[..., 3] > 0
    ys, xs = np.where(foreground)
    if ys.size == 0:
        raise ValueError(f"subject {subject_id}: the reference silhouette is empty ({mask_path or image_path})")
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Reference(subject_id, rgb[y0:y1, x0:x1], foreground[y0:y1, x0:x1])


def box_anchors(boxes: Mapping[int, Mapping[int, Sequence[float]]]) -> Dict[int, float]:
    """On-screen size per subject: the largest ``sqrt(box area)`` over its frames.

    Args:
        boxes: ``{subject id: {frame index: [x0, y0, x1, y1]}}``. Every frame of
            a trajectory counts, also those beyond the generated clip.

    Returns:
        ``{subject id: size}`` for the subjects with at least one non-degenerate
        box. Units are arbitrary; only ratios between subjects matter.
    """
    anchors: Dict[int, float] = {}
    for subject_id, trajectory in boxes.items():
        for box in trajectory.values():
            w = float(box[2]) - float(box[0])
            h = float(box[3]) - float(box[1])
            if w > 0 and h > 0:
                size = float(np.sqrt(w * h))
                if size > anchors.get(int(subject_id), 0.0):
                    anchors[int(subject_id)] = size
    return anchors


def _tile_dims(
    references: Sequence[Reference], anchors: Mapping[int, float], gamma: float
) -> List[Tuple[float, float]]:
    """Per-tile (height, width), the largest tile having geometric-mean size 1."""
    raw = [float(anchors.get(int(ref.subject_id), 0.0)) for ref in references]
    known = [v for v in raw if v > 0]
    top = max(known) if known else 0.0
    if top <= 0:
        rel = [1.0] * len(references)
    else:
        rel = [float(min(1.0, max(PACK_MIN_REL, (v / top) ** float(gamma)))) if v > 0 else -1.0 for v in raw]
        median = float(np.median([r for r in rel if r > 0]))
        rel = [median if r < 0 else r for r in rel]
    dims: List[Tuple[float, float]] = []
    for r, ref in zip(rel, references):
        crop_h, crop_w = ref.rgb.shape[:2]
        aspect = float(crop_w) / float(max(crop_h, 1))
        s = float(np.sqrt(max(aspect, 1e-6)))
        dims.append((float(r) / s, float(r) * s))
    return dims


def _pack_maxrects(
    dims: Sequence[Tuple[float, float]], canvas_w: int, canvas_h: int, k: float, order: Sequence[int], pad: int
) -> Optional[List[Slot]]:
    """Place the tiles ``dims * k`` with MAXRECTS best-short-side-fit, ``pad`` px apart.

    Returns the slots indexed like ``dims``, or None if a tile does not fit.
    """
    free = [(0, 0, canvas_w, canvas_h)]  # x, y, w, h
    out: List[Optional[Slot]] = [None] * len(dims)
    for i in order:
        ih = max(1, int(round(dims[i][0] * k)))
        iw = max(1, int(round(dims[i][1] * k)))
        th, tw = ih + pad, iw + pad
        if tw > canvas_w or th > canvas_h:
            return None
        best, best_gap = None, None
        for fr in free:
            fx, fy, fw, fh = fr
            if tw > fw or th > fh:
                continue
            gap = (min(fw - tw, fh - th), max(fw - tw, fh - th))
            if best_gap is None or gap < best_gap:
                best, best_gap = fr, gap
        if best is None:
            return None
        fx, fy, _, _ = best
        out[i] = (fy + pad // 2, fx + pad // 2, ih, iw)
        px0, py0, px1, py1 = fx, fy, fx + tw, fy + th
        split = []
        for fr in free:
            gx, gy, gw, gh = fr
            if px1 <= gx or px0 >= gx + gw or py1 <= gy or py0 >= gy + gh:
                split.append(fr)
                continue
            if px0 > gx:
                split.append((gx, gy, px0 - gx, gh))
            if px1 < gx + gw:
                split.append((px1, gy, gx + gw - px1, gh))
            if py0 > gy:
                split.append((gx, gy, gw, py0 - gy))
            if py1 < gy + gh:
                split.append((gx, py1, gw, gy + gh - py1))
        free = []
        for a in split:
            if a[2] <= 0 or a[3] <= 0:
                continue
            if not any(
                b is not a
                and b[0] <= a[0]
                and b[1] <= a[1]
                and b[0] + b[2] >= a[0] + a[2]
                and b[1] + b[3] >= a[1] + a[3]
                for b in split
            ):
                free.append(a)
    return out


def _pack_tiles(dims: Sequence[Tuple[float, float]], canvas_hw: Tuple[int, int]) -> List[Slot]:
    """Pack at the largest global scale that fits, found by bisection."""
    canvas_h, canvas_w = canvas_hw
    order = sorted(range(len(dims)), key=lambda i: -(dims[i][0] * dims[i][1]))
    lo, hi, best = _PACK_K_LO, _PACK_K_HI, None
    if _pack_maxrects(dims, canvas_w, canvas_h, lo, order, PACK_TILE_PAD) is None:
        hi = lo
        lo = 1e-3
    for _ in range(_PACK_K_ITERS):
        mid = 0.5 * (lo + hi)
        got = _pack_maxrects(dims, canvas_w, canvas_h, mid, order, PACK_TILE_PAD)
        if got is None:
            hi = mid
        else:
            lo, best = mid, got
    if best is None:
        best = _pack_maxrects(dims, canvas_w, canvas_h, 1e-3, order, PACK_TILE_PAD)
    return best or []


def _pack_cover(slots: Sequence[Slot], canvas_w: int, canvas_h: int) -> float:
    """Fraction of the canvas covered by the tile rectangles."""
    if not slots:
        return 0.0
    area = sum(s[2] * s[3] for s in slots)
    return float(area) / float(max(canvas_w * canvas_h, 1))


def _pack_mirror(slots: List[Slot], canvas_w: int, canvas_h: int, rng: np.random.Generator) -> List[Slot]:
    """Random horizontal / vertical mirror of the whole layout."""
    if not slots:
        return slots
    if bool(rng.integers(2)):
        slots = [(s[0], canvas_w - s[1] - s[3], s[2], s[3]) for s in slots]
    if bool(rng.integers(2)):
        slots = [(canvas_h - s[0] - s[2], s[1], s[2], s[3]) for s in slots]
    return slots


def packed_layout(
    references: Sequence[Reference],
    anchors: Mapping[int, float],
    canvas_hw: Tuple[int, int],
    rng: np.random.Generator,
) -> List[Slot]:
    """Size-proportional packing of the reference tiles: one slot per reference."""
    n = len(references)
    if n == 0:
        return []
    canvas_h, canvas_w = canvas_hw
    jitter = [
        float(np.exp(rng.uniform(np.log(float(PACK_JITTER[0])), np.log(float(PACK_JITTER[1]))))) for _ in range(n)
    ]
    best, best_cover = None, -1.0
    for mult in _PACK_GAMMA_LADDER:
        dims = _tile_dims(references, anchors, gamma=float(PACK_GAMMA) * mult)
        dims = [(h * jitter[i], w * jitter[i]) for i, (h, w) in enumerate(dims)]
        slots = _pack_tiles(dims, (canvas_h, canvas_w))
        cover = _pack_cover(slots, canvas_w, canvas_h)
        if cover > best_cover:
            best, best_cover = slots, cover
        if cover >= float(PACK_MIN_COVER):
            best = slots
            break
    return _pack_mirror(best or [], canvas_w, canvas_h, rng)


def compose_canvases(
    references: Sequence[Reference],
    colors: Mapping[int, np.ndarray],
    anchors: Mapping[int, float],
    canvas_hw: Tuple[int, int],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the appearance canvas and the identity canvas.

    Args:
        references: the appearance references, in ascending subject ID.
        colors: ``{subject id: (3,) uint8 RGB}`` subject-ID colours, the same
            ones used for the box video.
        anchors: on-screen sizes from :func:`box_anchors`.
        canvas_hw: (height, width) of both canvases, the size of the video.
        rng: generator for the layout jitter and mirror.

    Returns:
        ``(appearance_canvas, identity_canvas)``, both (H, W, 3) uint8 RGB with a
        black background: the first holds each reference's pixels inside its
        silhouette, the second the subject's colour inside the same silhouette.
    """
    canvas_h, canvas_w = canvas_hw
    appearance = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    identity = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    if not references:
        return appearance, identity

    slots = packed_layout(references, anchors, (canvas_h, canvas_w), rng)
    if len(slots) != len(references):
        raise ValueError(f"cannot fit {len(references)} appearance references on a {canvas_w}x{canvas_h} canvas")
    for (y0, x0, th, tw), ref in zip(slots, references):
        interpolation = cv2.INTER_AREA if tw < ref.rgb.shape[1] else cv2.INTER_LINEAR
        rgb_fit = cv2.resize(ref.rgb, (tw, th), interpolation=interpolation)
        alpha_fit = cv2.resize(ref.alpha.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
        appearance[y0 : y0 + th, x0 : x0 + tw][alpha_fit] = rgb_fit[alpha_fit]
        identity[y0 : y0 + th, x0 : x0 + tw][alpha_fit] = np.asarray(colors[ref.subject_id], dtype=np.uint8)
    return appearance, identity
