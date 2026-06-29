# Project Handoff, Setup, And Code Guide

This folder contains Manim Community Edition code for a didactic computational neuroscience video on action potentials and postsynaptic potentials. The current best script is the caption-first version:

- `action_potential_psp_video_captioned.py`

The older script is still present:

- `action_potential_psp_video.py`

Prefer the captioned script for continued work because it fixes the main readability issues: stable captions, clearer layout, fewer overlaps, and no active LaTeX dependency.

## Current Goal

The project creates a short educational video for ED1, "Developing didactic material to facilitate the dissemination of computational neuroscience." The current topic is:

> Action potentials and postsynaptic potentials in the brain.

The intended audience is graduate or advanced undergraduate students entering computational neuroscience. The video assumes basic biology and calculus, but not electrophysiology.

The scientific basis is the lecture deck:

`/Users/ronicksaraswat/Downloads/CSCE 790 - 1 - Introduction to modeling in neuroscience-2.pdf`

If sharing the project folder with someone else, also share that PDF or replace it with a local copy inside the project, because the current path points to the original user's Downloads folder.

## Environment

Use the conda-forge Manim environment. This avoids the `pycairo` build failure that happened with plain `pip install manim` on macOS when `cairo` and `pkg-config` were missing.

Recommended setup:

```bash
conda create -n manim-ce -c conda-forge python=3.12 manim numpy -y
conda activate manim-ce
```

The environment used during validation was:

- Python 3.12 from conda-forge
- Manim Community Edition 0.20.1
- NumPy
- FFmpeg from conda-forge
- Cairo/Pango/PyCairo from conda-forge

The captioned script intentionally renders equations with `Text` rather than `MathTex`, so draft rendering does not require a local LaTeX installation.

## Render Commands

From the project root:

```bash
conda activate manim-ce
cd /Users/ronicksaraswat/CompNeuroVideos
```

Quick full-video preview:

```bash
manim -pql action_potential_psp_video_captioned.py FullActionPotentialVideo
```

Higher-quality full render:

```bash
manim -pqh action_potential_psp_video_captioned.py FullActionPotentialVideo
```

Render one scene:

```bash
manim -pql action_potential_psp_video_captioned.py OpeningNeuronScene
```

Render all modular scenes as separate clips:

```bash
manim -ql action_potential_psp_video_captioned.py OpeningNeuronScene NeuronInputOutputScene MembraneIonScene RestingPotentialScene DepolarizationScene PostsynapticPotentialScene ActionPotentialScene RefractoryPropagationScene MyelinatedPropagationScene ComputationalBridgeScene ClosingSummaryScene
```

If preview opening causes issues on another machine, remove `-p`:

```bash
manim -ql action_potential_psp_video_captioned.py FullActionPotentialVideo
```

## Validated Outputs

The following validation was completed on this machine:

```bash
/Users/ronicksaraswat/miniforge3/envs/manim-ce/bin/python -m py_compile action_potential_psp_video_captioned.py
/Users/ronicksaraswat/miniforge3/envs/manim-ce/bin/manim -ql action_potential_psp_video_captioned.py FullActionPotentialVideo
```

The full low-quality output was written to:

`media/videos/action_potential_psp_video_captioned/480p15/FullActionPotentialVideo.mp4`

All 11 modular scenes were also rendered separately at low quality in:

`media/videos/action_potential_psp_video_captioned/480p15/`

Generated `media/` files can be deleted and regenerated. They are build artifacts, not source code.

## Main Source File

Use:

`action_potential_psp_video_captioned.py`

The file is organized into five main blocks:

1. Header comments with render examples.
2. Global style constants.
3. Reusable helper functions.
4. Scene implementation functions named `play_*`.
5. Manim scene classes and `SCENE_ORDER`.

## Global Style And Timing

Important constants near the top of the script:

```python
DARK_BG = "#08111F"
TEXT_COLOR = "#EAF2FF"
DIM_TEXT = "#9AA8BF"
MEMBRANE = "#5F6F8A"
NA_COLOR = "#F6A928"
K_COLOR = "#7E6BE8"
EPSP_COLOR = "#41E6B3"
IPSP_COLOR = "#F25F9B"
AP_COLOR = "#25D7FF"
THRESHOLD_COLOR = "#FFB000"
TIME_SCALE = 4.2
```

`TIME_SCALE` controls the pacing globally. Lower it for fast drafts. Raise it for slower classroom pacing.

Examples:

- `TIME_SCALE = 1.0` gives a short storyboard-style preview.
- `TIME_SCALE = 4.2` targets a roughly 8-10 minute didactic video.

The helper function `rt(seconds)` multiplies waits and animation run times by `TIME_SCALE`.

## Caption System

The captioned script is designed to work without voice-over. The main caption helpers are:

- `wrap_caption_text(...)`
- `caption(...)`
- `replace_caption(...)`
- `side_note(...)`

Captions are placed in a stable bottom band. When adding new content, keep important graphics above the caption band. Avoid placing axes, labels, or arrows in the bottom 1.2-1.5 units of the frame.

If captions are too long:

1. Shorten the sentence.
2. Split it across multiple caption beats.
3. Reduce `font_size` only as a last step.
4. Do not let captions overlap plots or diagrams.

## Helper Functions

Key reusable helpers:

- `section_title(...)`: creates the scene title and optional subtitle.
- `make_voltage_axes(...)`: creates membrane-voltage axes.
- `horizontal_voltage_line(...)`: draws resting and threshold reference lines.
- `plot_psps(...)`: plots postsynaptic potential traces.
- `plot_action_potential_waveform(...)`: plots the action potential waveform.
- `ion_particle(...)`: creates labeled Na+ or K+ particles.
- `random_ions(...)`: creates groups of ions with deterministic placement.
- `create_membrane_patch(...)`: builds lipid bilayer graphics.
- `draw_ion_channel(...)`: draws leak, voltage-gated, or pump-like channels.
- `current_arrow(...)`: creates ion/current arrows.
- `create_stylized_neuron(...)`: creates soma, dendrites, axon, hillock, terminals, and optional labels.
- `make_synapse(...)`: creates a small presynaptic terminal and synaptic cleft.
- `draw_myelin_and_nodes(...)`: creates myelin segments and nodes of Ranvier.
- `make_spike_marker(...)`: creates a traveling spike marker.
- `make_channel_panel(...)`: creates a compact Na+/K+ channel state panel.
- `make_state_panel(...)`: creates hyperpolarized/resting/depolarized state cards.

Prefer extending these helpers instead of duplicating shape construction across scenes.

## Scene Functions

Each scene has a function that contains the actual animation logic:

- `play_opening_neuron`
- `play_neuron_input_output`
- `play_membrane_ion_scene`
- `play_resting_potential_scene`
- `play_depolarization_scene`
- `play_postsynaptic_potential_scene`
- `play_action_potential_scene`
- `play_refractory_propagation_scene`
- `play_myelinated_propagation_scene`
- `play_computational_bridge_scene`
- `play_closing_summary_scene`

Each function accepts:

```python
scene: MovingCameraScene
clear: bool = False
```

When `clear=True`, the function clears the scene at the end. This is used by `FullActionPotentialVideo` so all sections play continuously in one render.

## Scene Classes

The modular scene classes are:

- `OpeningNeuronScene`
- `NeuronInputOutputScene`
- `MembraneIonScene`
- `RestingPotentialScene`
- `DepolarizationScene`
- `PostsynapticPotentialScene`
- `ActionPotentialScene`
- `RefractoryPropagationScene`
- `MyelinatedPropagationScene`
- `ComputationalBridgeScene`
- `ClosingSummaryScene`

The continuous full-video class is:

- `FullActionPotentialVideo`

`SCENE_ORDER` lists all modular scenes for reference.

## Conceptual Content

The video explains this pipeline:

1. Neurons receive many small synaptic inputs.
2. Dendrites and soma integrate EPSPs and IPSPs.
3. The axon hillock compares membrane voltage to threshold.
4. If threshold is reached, voltage-gated Na+ channels drive rapid depolarization.
5. Na+ channels then inactivate and K+ channels repolarize the membrane.
6. Slow K+ closing produces afterhyperpolarization.
7. Temporary Na+ channel unavailability creates a refractory region.
8. Action potentials propagate down axons.
9. Myelin speeds conduction by saltatory propagation between nodes of Ranvier.
10. Computational models simplify these mechanisms depending on scale.

Important scientific constraints already built into the captions:

- A single EPSP is not presented as usually sufficient for a spike.
- EPSPs and IPSPs are distinguished from action potentials.
- Action potentials are described as all-or-none once threshold is reached.
- Na+ influx is shown during depolarization.
- K+ efflux is shown during repolarization and afterhyperpolarization.
- Refractory period is linked to temporary channel unavailability.
- Myelin is described as increasing speed and energy efficiency by reducing continuous channel use.
- Integrate-and-fire and Hodgkin-Huxley are presented as different levels of abstraction.

## Adjusting The Video

### Duration

Change:

```python
TIME_SCALE = 4.2
```

For fast iteration:

```python
TIME_SCALE = 1.0
```

For a slower lecture video:

```python
TIME_SCALE = 4.8
```

### Colors

Edit the global constants. Keep the current semantic mapping unless there is a strong reason to change it:

- Na+: warm yellow-orange
- K+: purple/blue
- EPSP: green/cyan
- IPSP: red/magenta
- Action potential trace: bright cyan/blue
- Threshold: orange

### Captions

Search for:

```python
replace_caption(
```

or:

```python
caption(
```

Revise the text there. Keep captions short, direct, and scientifically accurate.

### Labels

Most diagram labels are created with `Text(...)` or `text_label(...)`. Search for the visible label text and edit it directly.

### Equations

Equations are currently plain `Text` objects for portability. If a machine has LaTeX installed and higher-quality typesetting is required, individual equation objects can be converted to `MathTex`, but then validation must include a render on that machine.

### Resolution And Quality

Manim quality flags:

- `-ql`: low quality, fast draft, 480p15
- `-qm`: medium quality
- `-qh`: high quality, usually 1080p60
- `-qk`: 4K if supported

Example:

```bash
manim -pqh action_potential_psp_video_captioned.py FullActionPotentialVideo
```

## Recommended Development Workflow With Codex

When continuing this work in Codex:

1. Ask Codex to inspect `action_potential_psp_video_captioned.py` before editing.
2. Ask for a short plan before changes if the edit affects scientific content or many scenes.
3. Prefer a separate new script for large redesigns.
4. Keep the original captioned script as a stable reference.
5. After edits, run:

```bash
/Users/ronicksaraswat/miniforge3/envs/manim-ce/bin/python -m py_compile action_potential_psp_video_captioned.py
```

6. Render at least the affected scene:

```bash
/Users/ronicksaraswat/miniforge3/envs/manim-ce/bin/manim -ql action_potential_psp_video_captioned.py ActionPotentialScene
```

7. If the edit affects shared helpers, render the full video:

```bash
/Users/ronicksaraswat/miniforge3/envs/manim-ce/bin/manim -ql action_potential_psp_video_captioned.py FullActionPotentialVideo
```

8. Inspect the generated MP4 visually for overlap, cropped text, misleading arrows, and clutter.

Do not accept "syntax passed" as proof that the video is visually or scientifically ready. Manim code can compile while still producing misaligned or overcrowded scenes.

## Common Problems

### `FileNotFoundError: latex`

This happened with the earlier script when `MathTex` tried to call a missing LaTeX executable. The captioned script avoids active `MathTex` and uses `Text` for equations. If this error appears again, search for `MathTex` or `Tex(` in the script and replace it or install a TeX distribution.

Search command:

```bash
rg -n "MathTex|Tex\\(" action_potential_psp_video_captioned.py
```

### `pycairo` Build Failure With Pip

Plain pip installation can fail on macOS if Cairo and `pkg-config` are missing. Use conda-forge instead:

```bash
conda create -n manim-ce -c conda-forge python=3.12 manim numpy -y
```

### Captions Or Text Overlap

Check whether the object is too close to the bottom caption band. Move it upward with:

```python
.to_edge(DOWN, buff=1.45)
```

or:

```python
.move_to(... + UP * 0.5)
```

For long text, use `side_note(...)` or shorten the caption.

### Render Is Slow

Use low quality and reduce `TIME_SCALE` while editing:

```python
TIME_SCALE = 1.0
```

Then restore the intended pacing before final export.

## What To Improve Next

Good next improvements:

- Add recorded narration aligned with the caption beats.
- Export captions as an `.srt` file if the video will be uploaded.
- Add subtle sound effects for spikes, synaptic release, threshold crossing, and saltatory jumps.
- Add a final bibliography or source slide if required by the course.
- Render at high quality and inspect at full resolution for small label clarity.
- If using voice-over, shorten some captions so they become anchors rather than full narration.

## Files To Keep Under Version Control

Keep:

- `action_potential_psp_video_captioned.py`
- `action_potential_psp_video.py` if you want the older baseline
- `PROMPT_TEMPLATE_NEUROSCIENCE_MANIM_VIDEOS.md`
- `PROJECT_HANDOFF_SETUP_AND_CODE_GUIDE.md`
- Any future source PDFs, notes, or scripts

Usually do not keep:

- `media/videos/...`
- `media/images/...`
- `media/texts/...`
- `review_frames/...`

Those are generated artifacts and can be recreated by Manim.

