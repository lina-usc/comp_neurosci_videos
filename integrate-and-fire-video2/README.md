# Integrate-and-Fire Neurons Video

This folder contains the Manim Community Edition source and assets for the integrate-and-fire neurons video.

## Main Files

- `integrate_and_fire_video_captioned.py` - main Manim script
- `assets/` - logos and acknowledgement images used in the video
- `media/videos/integrate_and_fire_video_captioned/1080p60/FullIntegrateAndFireVideo.mp4` - final rendered 1080p video
- `PROMPT_TEMPLATE_NEUROSCIENCE_MANIM_VIDEOS.md` - reusable prompt/template notes

The old action-potential/PSP video files have been removed from this folder.

## Requirements

Use the existing Conda environment:

```bash
conda activate comp-neuro-videos
```

The script uses Manim `MathTex`, so the TeX tools must be available. On this machine, the working render command includes the TeX paths below.

## Render The Full Video

From this folder:

```bash
cd /Users/baharsert/Desktop/CompNeuroVideos
conda activate comp-neuro-videos

PATH=/opt/homebrew/bin:/opt/anaconda3/envs/comp-neuro-videos/bin:$PATH \
TEXMFCNF=/opt/homebrew/Cellar/texlive/20260301/share/texmf-dist/web2c \
TEXMFROOT=/opt/homebrew/Cellar/texlive/20260301/share \
TEXMFDIST=/opt/homebrew/Cellar/texlive/20260301/share/texmf-dist \
/opt/anaconda3/envs/comp-neuro-videos/bin/manim -qh integrate_and_fire_video_captioned.py FullIntegrateAndFireVideo
```

The rendered file will be:

```text
media/videos/integrate_and_fire_video_captioned/1080p60/FullIntegrateAndFireVideo.mp4
```

## Quick Preview Render

For a faster low-resolution render:

```bash
PATH=/opt/homebrew/bin:/opt/anaconda3/envs/comp-neuro-videos/bin:$PATH \
TEXMFCNF=/opt/homebrew/Cellar/texlive/20260301/share/texmf-dist/web2c \
TEXMFROOT=/opt/homebrew/Cellar/texlive/20260301/share \
TEXMFDIST=/opt/homebrew/Cellar/texlive/20260301/share/texmf-dist \
/opt/anaconda3/envs/comp-neuro-videos/bin/manim -ql integrate_and_fire_video_captioned.py FullIntegrateAndFireVideo
```

## Render One Scene

Example:

```bash
PATH=/opt/homebrew/bin:/opt/anaconda3/envs/comp-neuro-videos/bin:$PATH \
TEXMFCNF=/opt/homebrew/Cellar/texlive/20260301/share/texmf-dist/web2c \
TEXMFROOT=/opt/homebrew/Cellar/texlive/20260301/share \
TEXMFDIST=/opt/homebrew/Cellar/texlive/20260301/share/texmf-dist \
/opt/anaconda3/envs/comp-neuro-videos/bin/manim -ql integrate_and_fire_video_captioned.py NonlinearAdaptiveScene
```

Common scene names are listed near the bottom of `integrate_and_fire_video_captioned.py` in `SCENE_ORDER`.

## Git Note

This local folder is not currently a git repository. To pull from the lab repo, clone the lab repository first or initialize/connect this folder to the correct remote.
