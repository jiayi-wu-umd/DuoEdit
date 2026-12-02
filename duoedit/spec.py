"""The description of an edit: ``edit.json`` files and jobs built from arguments.

An edit is a source video plus erasure masks (what to erase), box trajectories
(where new subjects go) and appearance references (what the new subjects look
like, one per trajectory). This module parses and validates the description.
"""

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

JOB_FILE = "edit.json"

_JOB_KEYS = ("source", "mask", "boxes", "references", "reference_masks", "prompt", "seed", "color_seed")
_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
MAX_SEED = 2**63 - 1

Paths = Union[str, Sequence[str], None]


class EditSpecError(ValueError):
    """An edit description that cannot be run; the message names the place."""


class InputWarning(UserWarning):
    """An input that can be run but probably does not do what was meant."""


@dataclass
class NewSubject:
    """A subject to synthesise: its box trajectory and its appearance reference."""

    reference: str  # absolute path of the image
    reference_mask: Optional[str] = None  # absolute path of its silhouette; None = alpha channel
    boxes: Dict[int, List[float]] = field(default_factory=dict)  # frame index -> [x0, y0, x1, y1] in source pixels
    boxes_mask: Optional[str] = None  # instead of ``boxes``: a mask whose tight box in every frame is used


@dataclass
class EditJob:
    """A validated edit; every path is absolute."""

    name: str  # results are named after it
    root: str  # directory the paths were relative to
    source: str
    prompt: str  # "" if absent
    masks: List[str]  # erasure masks (directories of PNG frames or videos); their union is erased
    subjects: List[NewSubject]  # new subjects; the position in the list is the subject ID
    seed: Optional[int] = None
    color_seed: Optional[int] = None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _read_json(path: str, where: str = "") -> Any:
    try:
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise EditSpecError(f"{where}{path}: not valid JSON ({e})") from e
    except UnicodeDecodeError as e:
        raise EditSpecError(f"{where}{path}: not a UTF-8 text file; save the JSON as UTF-8") from e


def _path_list(value: Any, name: str, where: str) -> List[Any]:
    """A field that holds one path or a list of paths -> list (empty if absent)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    raise EditSpecError(f"{where}: '{name}' must be a path or a list of paths")


def _resolve_path(root: str, value: Any, name: str, where: str, allow_dir: bool = False) -> str:
    """Resolve a path relative to ``root`` and check it exists."""
    if not isinstance(value, str) or not value:
        raise EditSpecError(f"{where}: {name} must be a non-empty path string")
    path = os.path.abspath(os.path.join(root, value))
    if not (os.path.isfile(path) or (allow_dir and os.path.isdir(path))):
        raise EditSpecError(f"{where}: {name} '{value}' not found (looked for {path})")
    return path


def _resolve_mask(root: str, value: Any, name: str, where: str) -> str:
    """A per-frame mask: a directory of frame images or a video, never a single image."""
    path = _resolve_path(root, value, name, where, allow_dir=True)
    if os.path.isfile(path) and path.lower().endswith(_IMAGE_EXTENSIONS):
        raise EditSpecError(
            f"{where}: {name} '{value}' is a single image; give a directory with one PNG per frame "
            f"(00000.png, 00001.png, ...) or a mask video"
        )
    return path


def _optional_seed(data: Dict[str, Any], name: str, where: str) -> Optional[int]:
    value = data.get(name)
    if value is None:
        return None
    if not _is_int(value) or not 0 <= value <= MAX_SEED:
        raise EditSpecError(f"{where}: '{name}' must be an integer between 0 and 2^63 - 1, got {value!r}")
    return value


def _load_boxes(path: str, where: str) -> Dict[int, List[float]]:
    """Read a box trajectory: ``{"<frame index>": [x0, y0, x1, y1], ...}``."""
    data = _read_json(path, where=f"{where}: ")
    if not isinstance(data, dict):
        raise EditSpecError(f'{where}: {path} must hold an object {{"<frame index>": [x0, y0, x1, y1]}}')
    boxes: Dict[int, List[float]] = {}
    for key, value in data.items():
        if not (key.isascii() and key.isdigit()):
            raise EditSpecError(f"{where}: {path}: frame index {key!r} is not a non-negative integer")
        frame = int(key)
        if frame in boxes:
            raise EditSpecError(f"{where}: {path}: frame {frame} is given more than once")
        is_box = (
            isinstance(value, list)
            and len(value) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value)
        )
        if not is_box:
            raise EditSpecError(f"{where}: {path}: frame {frame} must be [x0, y0, x1, y1] (four numbers)")
        x0, y0, x1, y1 = (float(v) for v in value)
        if x1 < x0 or y1 < y0:
            raise EditSpecError(
                f"{where}: {path}: frame {frame} has its corners reversed ({value}); a box is "
                f"[x0, y0, x1, y1] with the top-left corner first, not [x, y, width, height]"
            )
        boxes[frame] = [x0, y0, x1, y1]
    if not boxes:
        raise EditSpecError(f"{where}: {path} holds no box; a new subject needs a placement")
    if all(0.0 <= v <= 1.0 for box in boxes.values() for v in box):
        raise EditSpecError(
            f"{where}: {path}: every coordinate lies between 0 and 1; boxes are given in pixels of the "
            f"source video, not as fractions of its size"
        )
    return dict(sorted(boxes.items()))


def _build_job(data: Any, root: str, where: str, name: str) -> EditJob:
    """Validate an edit description (the content of an ``edit.json``) and resolve its paths."""
    if not isinstance(data, dict):
        raise EditSpecError(f"{where}: the top level must be an object")
    unknown = sorted(set(data) - set(_JOB_KEYS))
    if unknown:
        raise EditSpecError(f"{where}: unknown field(s) {unknown}; allowed fields are {list(_JOB_KEYS)}")

    if data.get("source") is None:
        raise EditSpecError(f"{where}: 'source' (the video to edit) is required")
    source = _resolve_path(root, data["source"], "source", where)

    prompt = data.get("prompt")
    if prompt is None:
        prompt = ""
    if not isinstance(prompt, str):
        raise EditSpecError(f"{where}: 'prompt' must be a string")

    masks = [_resolve_mask(root, m, f"mask {i}", where) for i, m in enumerate(_path_list(data.get("mask"), "mask", where))]

    raw_boxes = _path_list(data.get("boxes"), "boxes", where)
    raw_references = _path_list(data.get("references"), "references", where)
    raw_reference_masks = _path_list(data.get("reference_masks"), "reference_masks", where)
    if len(raw_boxes) != len(raw_references):
        raise EditSpecError(
            f"{where}: {len(raw_boxes)} box trajectories but {len(raw_references)} references; every new "
            f"subject needs one of each, in the same order"
        )
    if raw_reference_masks and len(raw_reference_masks) != len(raw_references):
        raise EditSpecError(
            f"{where}: {len(raw_reference_masks)} reference masks for {len(raw_references)} references; give "
            f"one per reference in the same order (null for an image with an alpha channel), or none"
        )
    subjects = []
    for i, (boxes, reference) in enumerate(zip(raw_boxes, raw_references)):
        subject = NewSubject(reference=_resolve_path(root, reference, f"reference {i}", where))
        if raw_reference_masks and raw_reference_masks[i] is not None:
            subject.reference_mask = _resolve_path(root, raw_reference_masks[i], f"reference mask {i}", where)
        if isinstance(boxes, str) and boxes.lower().endswith(".json"):
            subject.boxes = _load_boxes(_resolve_path(root, boxes, f"boxes {i}", where), where)
        else:
            subject.boxes_mask = _resolve_mask(root, boxes, f"boxes {i}", where)
        subjects.append(subject)

    if not masks and not subjects:
        raise EditSpecError(
            f"{where}: nothing to edit; give an erasure mask, box trajectories with references, or both"
        )
    if subjects and not prompt.strip():
        raise EditSpecError(
            f"{where}: a prompt is required when new subjects are added"
        )

    return EditJob(
        name=name,
        root=root,
        source=source,
        prompt=prompt,
        masks=masks,
        subjects=subjects,
        seed=_optional_seed(data, "seed", where),
        color_seed=_optional_seed(data, "color_seed", where),
    )


def load_job(path: str) -> EditJob:
    """Load and validate an edit.

    Args:
        path: an ``edit.json`` file, or a directory containing one. Paths inside
            the file are relative to the file's directory.

    Raises:
        FileNotFoundError: the file does not exist.
        EditSpecError: the description is malformed or refers to missing files.
    """
    json_path = os.path.join(path, JOB_FILE) if os.path.isdir(path) else path
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"edit description not found: {json_path}")
    json_path = os.path.abspath(json_path)
    root = os.path.dirname(json_path)
    stem = os.path.splitext(os.path.basename(json_path))[0]
    name = os.path.basename(root) if os.path.basename(json_path) == JOB_FILE else stem
    return _build_job(_read_json(json_path), root, json_path, name or stem)


def make_job(
    name: str,
    source: str,
    mask: Paths = None,
    boxes: Paths = None,
    references: Paths = None,
    reference_masks: Paths = None,
    prompt: str = "",
    seed: Optional[int] = None,
    color_seed: Optional[int] = None,
) -> EditJob:
    """Build and validate an edit from arguments instead of an ``edit.json``.

    Args:
        name: name of the edit; results are named after it.
        source: the video to edit.
        mask: erasure masks, one path or several (directories of PNG frames or videos).
        boxes: box trajectories of the new subjects, one json file per subject
            (or a mask, whose tight box in every frame is used).
        references: appearance references, one image per new subject, in the order of ``boxes``.
        reference_masks: silhouettes of the references, in the same order;
            not needed for images with an alpha channel.
        prompt: text for the details that the spatial controls and the references leave
            open, such as secondary motion and physical effects; not needed when the
            edit only erases.
        seed, color_seed: as in ``edit.json``.

    Paths are relative to the current directory.

    Raises:
        EditSpecError: the description is malformed or refers to missing files.
    """
    data: Dict[str, Any] = {"source": source, "prompt": prompt}
    for key, value in (("mask", mask), ("boxes", boxes), ("references", references), ("reference_masks", reference_masks)):
        if value:
            data[key] = value
    if seed is not None:
        data["seed"] = seed
    if color_seed is not None:
        data["color_seed"] = color_seed
    return _build_job(data, os.getcwd(), "the given inputs", name)


def find_jobs(path: str) -> List[str]:
    """List the edit descriptions under ``path``, each loadable with :func:`load_job`.

    ``path`` may be a json file, a job directory (containing ``edit.json``), or a
    directory whose sub-directories are job directories (returned sorted by name).
    """
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        raise FileNotFoundError(f"no such file or directory: {path}")
    single = os.path.join(path, JOB_FILE)
    if os.path.isfile(single):
        return [single]
    jobs = [os.path.join(path, d, JOB_FILE) for d in sorted(os.listdir(path))]
    jobs = [j for j in jobs if os.path.isfile(j)]
    if not jobs:
        raise FileNotFoundError(f"no {JOB_FILE} found in {path} or in its sub-directories")
    return jobs
