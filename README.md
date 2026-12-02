<div align="center">

# DuoEdit: A Unified Local Video Editing Model Learning Only Two Primitive Operators

<p>
  <a href="https://jiayi-wu-leo.github.io/">Jiayi Wu</a><sup>1,*</sup> &nbsp;·&nbsp;
  <a href="https://www.hm-cai.com/">Haoming Cai</a><sup>1,*</sup> &nbsp;·&nbsp;
  <a href="https://robotics.umd.edu/clark/faculty/1168/Cornelia-Ferm%C3%BCller">Cornelia Fermüller</a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://yezhouyang.engineering.asu.edu/">Yezhou Yang</a><sup>2</sup> &nbsp;·&nbsp;
  <a href="https://furong-huang.com/">Furong Huang</a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://www.cs.umd.edu/people/metzler">Christopher Metzler</a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://robotics.umd.edu/clark/faculty/350/Yiannis-Aloimonos">Yiannis Aloimonos</a><sup>1</sup>
</p>

<sup>1</sup>**University of Maryland, College Park** &nbsp;·&nbsp; <sup>2</sup>**Arizona State University** &nbsp;·&nbsp; <sup>*</sup>Equal contribution

[![Project Page](https://img.shields.io/badge/Project-Page-yellow?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ5ZWxsb3ciIHN0cm9rZS13aWR0aD0iMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48Y2lyY2xlIGN4PSIxMiIgY3k9IjEyIiByPSIxMCIvPjxsaW5lIHgxPSIyIiB5MT0iMTIiIHgyPSIyMiIgeTI9IjEyIi8+PHBhdGggZD0iTTEyIDJhMTUuMyAxNS4zIDAgMCAxIDQgMTAgMTUuMyAxNS4zIDAgMCAxLTQgMTAgMTUuMyAxNS4zIDAgMCAxLTQtMTAgMTUuMyAxNS4zIDAgMCAxIDQtMTB6Ii8+PC9zdmc+)](https://jiayi-wu-leo.github.io/duoedit/)
[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv&logoColor=red)](https://arxiv.org/abs/2611.35509)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue)](https://huggingface.co/JiayiWuLeo/DuoEdit)
[![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github)](https://github.com/jiayi-wu-umd/DuoEdit)

</div>

---

> **TL;DR** — DuoEdit is a unified local video editing model that learns only two primitive
> operators, removal and insertion, from simple paired videos. The two operators are
> controlled by independent conditions that can be activated together, so replacement and
> mixed multi-subject edits are performed zero-shot in a single inference run, with precise
> spatial control over each subject.

<div align="center">
<img src="assets/teaser.jpg" alt="DuoEdit teaser" width="100%">
</div>

This repository contains the inference code. The model weights are hosted on
[Hugging Face](https://huggingface.co/JiayiWuLeo/DuoEdit).

## Installation

```bash
git clone https://github.com/jiayi-wu-umd/DuoEdit.git
cd DuoEdit

conda create -n duoedit python=3.10 -y
conda activate duoedit
pip install -r requirements.txt
```

If you need a specific CUDA build of PyTorch, install it first by following the
instructions on [pytorch.org](https://pytorch.org/get-started/locally/). `flash-attn` is
optional and is used automatically when it is installed.

Tested on Linux with Python 3.10 and PyTorch 2.11.

## Model weights

Download the base model and the DuoEdit weights into `models/`:

```bash
hf download alibaba-pai/Wan2.2-Fun-A14B-Control --local-dir models/Wan2.2-Fun-A14B-Control
hf download JiayiWuLeo/DuoEdit --local-dir models/DuoEdit
```

Expected layout:

```
models/
├── Wan2.2-Fun-A14B-Control/
│   ├── high_noise_model/        config.json, diffusion_pytorch_model.safetensors
│   ├── low_noise_model/         config.json, diffusion_pytorch_model.safetensors
│   ├── Wan2.1_VAE.pth
│   ├── models_t5_umt5-xxl-enc-bf16.pth
│   └── google/umt5-xxl/
└── DuoEdit/
    ├── config.json
    ├── duoedit_high_noise.safetensors
    └── duoedit_low_noise.safetensors
```

## Quick start

Give the inputs of an edit directly on the command line. This one replaces a subject:

```bash
python inference.py \
    --base_model models/Wan2.2-Fun-A14B-Control \
    --weights models/DuoEdit \
    --source clip.mp4 \
    --mask dog_mask/ \
    --boxes cat_boxes.json \
    --references cat.png \
    --prompt "Replace the marked object with a tabby cat." \
    --output outputs
```

This writes `outputs/clip_edited.mp4`.

| Argument | Meaning |
|---|---|
| `--source` | the video to edit, 16 fps |
| `--mask` | erasure masks: what to erase from the source. One or more masks, each with one binary mask per frame, as a directory of frame images or a video; white is erased |
| `--boxes` | box trajectories: where the new subjects go. One json file per new subject, `{"<frame index>": [x0, y0, x1, y1], ...}` in pixels of the source video. A mask can be given instead of a json file; its tight box in every frame is used |
| `--references` | appearance references: what the new subjects look like. One image per new subject, in the order of `--boxes` |
| `--reference_masks` | silhouettes of the references, in the same order. Not needed for images with an alpha channel |
| `--prompt` | text for the details that the spatial controls and the appearance references leave open, such as secondary motion and physical effects. Not needed when the edit only erases |

The inputs can be combined freely, and everything is edited in one run: `--mask` alone
removes what it covers, `--boxes` with `--references` inserts new subjects, and all three
together replace subjects or mix several edits. Removal and insertion are the two
operators the model is trained on; replacement and mixed edits are zero-shot compositions
of them.

<details>
<summary>Options of <code>inference.py</code> (also shown by <code>python inference.py --help</code>)</summary>

| Option | Default | Meaning |
|---|---|---|
| `--source`, `--mask`, `--boxes`, `--references`, `--reference_masks`, `--prompt` | | the inputs of one edit, see above |
| `--input` | | for [batch inference](#batch-inference): a directory of job directories; a single job directory or json file also works |
| `--output` | | directory for the results |
| `--base_model`, `--weights` | | the two model folders (not needed with `--conditioning_only`) |
| `--seed` | 42 | seed of the initial noise and of the reference-canvas layout; in batch inference it overrides the seeds of the `edit.json` files |
| `--color_seed` | 1234 | seed of the colours that tie each reference to its box trajectory |
| `--sample_size` | 960 | output area is about `sample_size²` pixels at the source aspect ratio, sides rounded to multiples of 32 (16:9 gives 1280×704) |
| `--num_frames` | 81 | frames to generate, of the form `4k + 1`; the model was trained with 81 |
| `--steps` | 25 | denoising steps |
| `--guidance_scale` | 4.5 | classifier-free guidance on the text prompt; values up to 1 disable it |
| `--fps` | 16 | frame rate of the saved videos |
| `--expert_swap` | `auto` | `on` keeps only the expert in use (high-noise or low-noise) on the GPU, which fits 80 GB cards; `off` keeps both there; `auto` picks `on` for GPUs with less than 100 GB |
| `--save_grid` | | also save the conditioning inputs next to the result |
| `--conditioning_only` | | only build the conditioning inputs and save an overview of them; the model is not loaded and no GPU is needed |
| `--overwrite` | | redo edits whose result already exists |

</details>

## Batch inference

To run many edits in one call, with the model loaded once, give each edit its own
directory with an `edit.json` and pass the parent directory as `--input`:

```
jobs/
├── edit_a/
│   ├── edit.json
│   ├── source.mp4
│   ├── masks/
│   ├── boxes/
│   └── refs/
└── edit_b/
    └── ...
```

```bash
python inference.py \
    --base_model models/Wan2.2-Fun-A14B-Control \
    --weights models/DuoEdit \
    --input jobs --output outputs
```

An `edit.json` names the inputs of one edit, with paths relative to its directory:

```json
{
  "source": "source.mp4",
  "mask": ["masks/0", "masks/1"],
  "boxes": ["boxes/0.json", "boxes/1.json"],
  "references": ["refs/0.png", "refs/1.png"],
  "reference_masks": ["refs/0_mask.png", "refs/1_mask.png"],
  "prompt": "The potted herb plant sits stationary on the wooden table ...",
  "seed": 42
}
```

`source`, `mask`, `boxes`, `references`, `reference_masks` and `prompt` are the inputs
described under [Quick start](#quick-start); `seed` (default 42) and `color_seed` (default
1234) are optional. The results are named after the job directories: `edit_a_edited.mp4`,
`edit_b_edited.mp4`.

## Examples

`examples/` holds four jobs:

| Example | Edit | Inputs |
|---|---|---|
| `remove_kitesurfer` | remove a kitesurfer from the sea | mask |
| `insert_lantern` | insert a lit lantern that illuminates the grass around it | boxes, reference |
| `insert_man_and_bucket` | insert two interacting subjects: a man who talks with one hand resting on a red bucket | 2 boxes, 2 references |
| `mixed_kitchen` | insert a potted plant, remove a knife and replace a muffin tin with a red baking dish | 2 masks, 2 boxes, 2 references |

Run them as a batch:

```bash
python inference.py \
    --base_model models/Wan2.2-Fun-A14B-Control \
    --weights models/DuoEdit \
    --input examples --output outputs
```

or a single one with `--input examples/insert_lantern`.

## Preparing your own inputs

1. **Source video.** Convert the clip to 16 fps and keep at most 81 frames, about five
   seconds (`ffmpeg -i in.mp4 -vf fps=16 -frames:v 81 -an source.mp4`). Annotate this
   converted video: masks and boxes are indexed by its frames.
2. **Erasure masks.** Segment each subject to erase through the clip with any video
   segmentation model and save one black-and-white PNG per frame, named by frame index
   (`00000.png`, `00001.png`, …), with the subject in white. Mask the subject itself; its
   shadow or reflection does not have to be masked.
3. **Box trajectories.** For each new subject, write one box per frame in which it is
   visible, in pixels of the source video. A box sets where the subject is and how large
   it is, not its pose.
4. **Appearance references.** One image of each new subject with its silhouette: a cut-out
   with an alpha channel, or an image plus a mask image of the same size. Show the whole
   subject, unoccluded. The reference does not need to match the pose, scale or viewpoint
   of the target video.
5. **Prompt.** The text mainly supplies the details that the spatial controls and the
   appearance references leave open, such as secondary motion and physical effects. An
   edit that only erases needs no prompt.

Add `--conditioning_only` to check the inputs before running the model. It runs on CPU and
saves `<name>_grid.mp4`, an overview of the appearance canvas, the box video, the identity
canvas, the erasure mask and the source video.

## Acknowledgements

DuoEdit is built on [Wan2.2](https://github.com/Wan-Video/Wan2.2) and its
[Wan2.2-Fun-A14B-Control](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-Control)
variant, and this repository includes a small part of
[VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) (see [NOTICE](NOTICE)). The
training data is constructed from the
[VOR](https://huggingface.co/datasets/FudanCVL/EffectErase) dataset of
[EffectErase](https://arxiv.org/abs/2603.19224), with subject tracking by
[SAM 3.1](https://github.com/facebookresearch/sam3) and reference augmentation by
[HunyuanImage-3.0-Instruct-Distil](https://huggingface.co/tencent/HunyuanImage-3.0-Instruct-Distil).
The example videos come from [DAVIS](https://davischallenge.org/),
[VOR](https://huggingface.co/datasets/FudanCVL/EffectErase),
[CoinVE-200K](https://arxiv.org/abs/2608.17566) and
[HOIGen-1M](https://arxiv.org/abs/2503.23715). We thank the authors of these projects for
making their work available.

## License

The code is released under the [Apache License 2.0](LICENSE). Third-party components are
listed in [NOTICE](NOTICE). The DuoEdit weights are a derivative adapter for
Wan2.2-Fun-A14B-Control and require the base model, which is distributed by its authors
under its own license. The example media contain or are derived from videos of third-party
datasets and remain subject to the terms of their sources.

## Citation

```bibtex
@misc{wu2026duoeditunifiedlocalvideo,
      title={DuoEdit: A Unified Local Video Editing Model Learning Only Two Primitive Operators}, 
      author={Jiayi Wu and Haoming Cai and Cornelia Fermuller and Yezhou Yang and Furong Huang and Christopher Metzler and Yiannis Aloimonos},
      year={2026},
      eprint={2611.35509},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.35509}, 
}
```
