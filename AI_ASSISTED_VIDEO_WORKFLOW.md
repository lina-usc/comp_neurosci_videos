# AI-Assisted Video Workflow

This document records the process used for the current Action Potentials and
Postsynaptic Potentials draft so reviewers can audit both the generated output
and the code/ML-dependent workflow behind it.

## Current Video Draft

Primary source file:

- `action_potential_psp_video_captioned.py`

Supporting source files:

- `action_potential_psp_video.py`: earlier draft retained for comparison.
- `01_AP_and_PSP/AP_and_PSP_video.ipynb`: original exploratory Jupyter notebook.
- `01_AP_and_PSP/AP_and_PSP_video_marimo.py`: diffable marimo companion notebook.
- `PROMPT_TEMPLATE_NEUROSCIENCE_MANIM_VIDEOS.md`: reusable prompt template.
- `prompts/action_potential_psp_video_prompt.md`: topic-specific prompt for this draft.
- `PROJECT_HANDOFF_SETUP_AND_CODE_GUIDE.md`: implementation notes and render guide.
- `assets/`: logos used in the captioned draft.

Generated Manim render artifacts are intentionally not committed. They should be
regenerated locally into `media/`, which is ignored by git.

## Process Summary

1. Scientific scope was defined from the project goal and the introductory
   neuroscience material for action potentials and postsynaptic potentials.
2. A coding assistant was asked to generate a caption-first Manim Community
   Edition video using the topic-specific prompt in
   `prompts/action_potential_psp_video_prompt.md`.
3. The first generated script was kept as `action_potential_psp_video.py`.
4. The draft was iterated into `action_potential_psp_video_captioned.py` to make
   captions stable, reduce visual overlap, add a persistent LINA mark, and add a
   funding acknowledgement scene.
5. The final render path is deterministic Manim/Python code. No ML model is
   required at render time.
6. Validation commands are listed below so reviewers can reproduce the local
   checks.

## What Reviewers Can Audit

- The topic-specific AI prompt and requested constraints.
- The final Manim source code and all helper functions.
- The scene sequence and caption text in `SCENE_ORDER` and the `play_*`
  functions.
- The marimo notebook companion, which is easier to review than the original
  Jupyter JSON.
- The exact commands used to compile and render local previews.

## Known Gaps

- The original local lecture PDF path referenced during development was not
  committed because it lived outside this repository. If the source material can
  be redistributed, place it under a documented source-material directory and
  update the paths in `PROJECT_HANDOFF_SETUP_AND_CODE_GUIDE.md`.
- The full private chat transcript with the coding assistant is not included.
  The committed prompt documents the reproducible request that matches this
  draft's code architecture and constraints.

## Reproducible Environment

Create the environment:

```bash
conda env create -f environment.yml
conda activate comp-neuro-videos
```

If the environment already exists:

```bash
conda env update -f environment.yml --prune
conda activate comp-neuro-videos
```

## Validation Commands

Compile the main draft:

```bash
python -m py_compile action_potential_psp_video_captioned.py
```

Render a quick representative scene:

```bash
manim -ql action_potential_psp_video_captioned.py OpeningNeuronScene
```

Render the full draft at low quality:

```bash
manim -ql action_potential_psp_video_captioned.py FullActionPotentialVideo
```

Open the marimo notebook:

```bash
marimo edit 01_AP_and_PSP/AP_and_PSP_video_marimo.py
```

## Suggested PR Checklist

- Confirm `python -m py_compile action_potential_psp_video_captioned.py` passes.
- Render at least `OpeningNeuronScene` at low quality.
- Render the full video at low quality if time allows.
- Review captions for scientific accuracy and visual overlap.
- Review `prompts/action_potential_psp_video_prompt.md` and this workflow note.
- Keep generated `media/` files out of the commit.
