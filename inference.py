"""Run DuoEdit.

The inputs of an edit are a source video, erasure masks, box trajectories with
appearance references, and a text prompt. They are given directly on the
command line or, for batch inference, by one ``edit.json`` per edit (see the
README).
"""

import argparse
import os
import sys
import time
import warnings
from typing import Dict, List, Optional

from duoedit.spec import MAX_SEED, EditJob, EditSpecError, InputWarning, find_jobs, load_job, make_job

TRAINED_FRAMES = 81

DESCRIPTION = """\
DuoEdit inference: remove, insert and replace subjects in a video.

An erasure mask says what to erase; box trajectories with appearance references say
where new subjects go and what they look like. Any combination is one edit.

Edits whose result already exists in --output are skipped unless --overwrite is given.
"""

EPILOG = """\
files written per edit:
  <output>/<name>_edited.mp4   the edited video
  <output>/<name>_grid.mp4     with --save_grid or --conditioning_only, a 2 x 4 overview:
                                 appearance canvas | box video | identity canvas | erasure mask
                                 source video      | result    | -               | -
<name> is the name of the source file (clip.mp4 gives clip_edited.mp4), or, in batch
inference, the name of the job directory.

examples:
  # one edit given directly on the command line: replace a subject; writes outputs/clip_edited.mp4
  python inference.py --base_model path/to/Wan2.2-Fun-A14B-Control --weights path/to/DuoEdit \\
      --source clip.mp4 --mask dog_mask/ --boxes cat_boxes.json --references cat.png \\
      --prompt "Replace the marked object with a tabby cat." \\
      --output outputs

  # removal needs only a mask
  python inference.py --base_model path/to/Wan2.2-Fun-A14B-Control --weights path/to/DuoEdit \\
      --source clip.mp4 --mask dog_mask/ --output outputs

  # batch inference: run every job directory (each with an edit.json) below a directory
  python inference.py --base_model path/to/Wan2.2-Fun-A14B-Control --weights path/to/DuoEdit \\
      --input examples --output outputs --save_grid

  # only check the inputs of an edit on CPU, without loading the model
  python inference.py --input examples/insert_lantern --output outputs --conditioning_only
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=DESCRIPTION, epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    edit = parser.add_argument_group(
        "the edit: either --source with --mask and/or --boxes and --references, or --input for batch inference"
    )
    edit.add_argument("--source", metavar="VIDEO", help="the video to edit, 16 fps")
    edit.add_argument(
        "--mask",
        nargs="+",
        metavar="PATH",
        help="erasure masks: what to erase from the source. One or more masks, each with one binary mask per "
        "frame, as a directory of frame images or a video (white = erased)",
    )
    edit.add_argument(
        "--boxes",
        nargs="+",
        metavar="PATH",
        help="box trajectories: where the new subjects go. One json file per new subject, "
        '{"<frame index>": [x0, y0, x1, y1], ...} in pixels of the source video. A mask can be given '
        "instead of a json file; its tight box in every frame is used",
    )
    edit.add_argument(
        "--references",
        nargs="+",
        metavar="IMAGE",
        help="appearance references: what the new subjects look like. One image per new subject, in the "
        "order of --boxes",
    )
    edit.add_argument(
        "--reference_masks",
        nargs="+",
        metavar="IMAGE",
        help="silhouettes of the references, in the same order (non-black = subject). Not needed for "
        "images with an alpha channel",
    )
    edit.add_argument(
        "--prompt",
        default="",
        metavar="TEXT",
        help="text for the details that the spatial controls and the appearance references leave open, "
        "such as secondary motion and physical effects. Not needed when the edit only erases",
    )
    edit.add_argument(
        "--input",
        metavar="PATH",
        help="batch inference: a directory of job directories, each containing an edit.json. A single job "
        "directory or edit.json file also works",
    )

    parser.add_argument("--output", required=True, metavar="DIR", help="directory the results are written to")
    parser.add_argument(
        "--base_model",
        default=None,
        metavar="DIR",
        help="local folder of alibaba-pai/Wan2.2-Fun-A14B-Control, containing high_noise_model/, "
        "low_noise_model/, Wan2.1_VAE.pth, models_t5_umt5-xxl-enc-bf16.pth and google/umt5-xxl/ "
        "(not needed with --conditioning_only)",
    )
    parser.add_argument(
        "--weights",
        default=None,
        metavar="DIR",
        help="local folder of the DuoEdit weights, containing duoedit_high_noise.safetensors, "
        "duoedit_low_noise.safetensors and config.json (not needed with --conditioning_only)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="N",
        help="seed of the initial noise and of the reference-canvas layout; in batch inference it "
        "overrides 'seed' of the edit.json files (default: 42)",
    )
    parser.add_argument(
        "--color_seed",
        type=int,
        default=None,
        metavar="N",
        help="seed of the colours that tie each reference to its box trajectory; in batch inference it "
        "overrides 'color_seed' of the edit.json files (default: 1234)",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=960,
        metavar="N",
        help="output resolution: about sample_size^2 pixels at the source aspect ratio, sides rounded "
        "to multiples of 32; 960 gives 1280x704 for a 16:9 source (default: %(default)s)",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=81,
        metavar="N",
        help="number of frames to generate, of the form 4k+1 (other values are rounded down); "
        "shorter sources use the frames they have (default: %(default)s)",
    )
    parser.add_argument("--steps", type=int, default=25, metavar="N", help="denoising steps (default: %(default)s)")
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=4.5,
        metavar="S",
        help="classifier-free guidance scale on the text prompt; <= 1 disables guidance (default: %(default)s)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=16,
        metavar="N",
        help="frame rate of the saved videos; the model works at 16 fps (default: %(default)s)",
    )
    parser.add_argument(
        "--expert_swap",
        choices=["auto", "on", "off"],
        default="auto",
        help="'on' keeps only the expert in use (high-noise or low-noise) on the GPU, 'off' keeps both "
        "there, 'auto' picks 'on' for GPUs with less than 100 GB (default: %(default)s)",
    )
    parser.add_argument(
        "--save_grid", action="store_true", help="also save <name>_grid.mp4, the conditioning inputs next to the result"
    )
    parser.add_argument(
        "--conditioning_only",
        action="store_true",
        help="only build the conditioning inputs and save <name>_grid.mp4; the model is not loaded "
        "and no GPU is needed. Use it to check the inputs of an edit",
    )
    parser.add_argument("--overwrite", action="store_true", help="redo edits whose result already exists")
    return parser


def output_files(output_dir: str, name: str) -> Dict[str, str]:
    return {
        "video": os.path.join(output_dir, f"{name}_edited.mp4"),
        "grid": os.path.join(output_dir, f"{name}_grid.mp4"),
    }


def save_video(video, path: str, fps: int) -> None:
    """Save a (1, 3, F, H, W) video in [0, 1] as mp4."""
    from videox_fun.utils.utils import save_videos_grid

    partial = path[: -len(".mp4")] + ".partial.mp4"
    save_videos_grid(video, partial, rescale=False, n_rows=1, fps=fps)
    os.replace(partial, path)


def save_grid(cond, path: str, fps: int, result=None) -> None:
    """Save the overview of the conditioning inputs (and the result) as mp4, frame by frame."""
    import imageio

    from duoedit.conditioning import grid_frames

    partial = path[: -len(".mp4")] + ".partial.mp4"
    with imageio.get_writer(partial, fps=fps) as writer:
        for frame in grid_frames(cond, result):
            writer.append_data(frame)
    os.replace(partial, path)


def show_warning(message, category, filename, lineno, file=None, line=None) -> None:
    """Print warnings about the inputs of an edit as plain lines under that edit."""
    if issubclass(category, InputWarning):
        print(f"      warning: {message}", file=sys.stderr, flush=True)
    else:
        _show_other_warning(message, category, filename, lineno, file, line)


_show_other_warning = warnings.showwarning


def load_jobs(parser: argparse.ArgumentParser, args: argparse.Namespace) -> List[EditJob]:
    """Read and validate every edit description before anything is run."""
    direct = [args.source, args.mask, args.boxes, args.references, args.reference_masks]
    if args.input and any(direct):
        parser.error("give either --input or --source with --mask/--boxes/--references, not both")
    if not args.input:
        if not args.source:
            parser.error("give --input, or --source with --mask and/or --boxes and --references")
        name = os.path.splitext(os.path.basename(args.source))[0]
        try:
            return [
                make_job(
                    name,
                    args.source,
                    mask=args.mask,
                    boxes=args.boxes,
                    references=args.references,
                    reference_masks=args.reference_masks,
                    prompt=args.prompt.strip(),
                )
            ]
        except EditSpecError as error:
            parser.error(str(error))

    try:
        job_files = find_jobs(args.input)
    except FileNotFoundError as error:
        parser.error(str(error))
    jobs, errors = [], []
    for job_file in job_files:
        try:
            jobs.append(load_job(job_file))
        except (EditSpecError, FileNotFoundError) as error:
            errors.append(str(error))
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        parser.exit(2, f"{len(errors)} of {len(job_files)} edit description(s) are invalid; nothing was run\n")
    return jobs


def load_pipeline(parser: argparse.ArgumentParser, args: argparse.Namespace):
    """Load the model."""
    import torch

    warnings.filterwarnings("ignore", message=r".*torch\.cuda\.amp\.autocast.*", category=FutureWarning)
    warnings.filterwarnings("ignore", message=r"Padding mask is disabled when using scaled_dot_product_attention.*")
    from duoedit.pipeline import DuoEditPipeline, ModelFilesError

    try:
        return DuoEditPipeline.from_pretrained(args.base_model, args.weights, expert_swap=args.expert_swap)
    except ModelFilesError as error:
        parser.exit(2, f"error: {error}\n")
    except RuntimeError as error:
        if torch.cuda.is_available():
            raise
        parser.exit(2, f"error: {error} (--conditioning_only checks the inputs of an edit on CPU)\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.conditioning_only and not (args.base_model and args.weights):
        parser.error("--base_model and --weights are required (or pass --conditioning_only to only check the inputs)")
    for name in ("sample_size", "num_frames", "steps", "fps"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be a positive integer")
    for name in ("seed", "color_seed"):
        value = getattr(args, name)
        if value is not None and not 0 <= value <= MAX_SEED:
            parser.error(f"--{name} must be between 0 and 2^63 - 1")
    warnings.showwarning = show_warning
    warnings.simplefilter("always", InputWarning)
    if args.num_frames > TRAINED_FRAMES:
        print(
            f"note: the model was trained with {TRAINED_FRAMES} frames; --num_frames {args.num_frames} is "
            f"accepted but untested",
            file=sys.stderr,
        )

    jobs = load_jobs(parser, args)
    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)
    result_kind = "grid" if args.conditioning_only else "video"
    pending = {
        job.name
        for job in jobs
        if args.overwrite or not os.path.isfile(output_files(output_dir, job.name)[result_kind])
    }
    print(f"{len(jobs)} edit(s), {len(pending)} to run -> {output_dir}", flush=True)

    pipeline = None
    if pending and not args.conditioning_only:
        pipeline = load_pipeline(parser, args)

    from duoedit.conditioning import build_conditioning

    failed = 0
    for index, job in enumerate(jobs, start=1):
        files = output_files(output_dir, job.name)
        print(f"[{index}/{len(jobs)}] {job.name}", flush=True)
        if job.name not in pending:
            print(f"      {files[result_kind]} exists, skipped (--overwrite redoes it)", flush=True)
            continue

        start = time.time()
        try:
            cond = build_conditioning(
                job,
                sample_size=args.sample_size,
                num_frames=args.num_frames,
                seed=args.seed,
                color_seed=args.color_seed,
            )
        except (ValueError, OSError) as error:
            failed += 1
            print(f"      FAILED to build the conditioning: {error}", file=sys.stderr, flush=True)
            continue
        print(
            f"      {cond.width}x{cond.height}, {cond.num_frames} frames, seed {cond.seed}, "
            f"color_seed {cond.color_seed}\n      prompt: {cond.prompt}",
            flush=True,
        )

        if args.conditioning_only:
            save_grid(cond, files["grid"], fps=args.fps)
            print(f"      saved {files['grid']} ({time.time() - start:.0f} s)", flush=True)
            continue

        video = pipeline(cond, num_inference_steps=args.steps, guidance_scale=args.guidance_scale)
        if args.save_grid:
            save_grid(cond, files["grid"], fps=args.fps, result=video)
        save_video(video, files["video"], fps=args.fps)
        print(f"      saved {files['video']} ({time.time() - start:.0f} s)", flush=True)

    if failed:
        print(f"{failed} edit(s) failed", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
