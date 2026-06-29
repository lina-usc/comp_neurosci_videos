# Computational Neuroscience Videos

This repository contains Manim-based videos on computational neuroscience. Producing these videos is part of the [NSF CAREER Award #2437304](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2437304&HistoricalAwards=false). The currently available short video is proof of the feasibility of the educational goals described in this proposal. 

The demo video is available on YouTube and in the `videos` subdirectory of this project. The notebook with the code to produce this video is available at the root of the project.

[![Watch the video](https://raw.githubusercontent.com/lina-usc/comp_neurosci_videos/main/videos/izhikevich_demo.png)](https://youtu.be/EVueoSMCMlQ)

## Video 1: Action Potentials And Postsynaptic Potentials

The current draft for the first planned video is source-controlled in this repository.

Primary source:

- `action_potential_psp_video_captioned.py`

Supporting review material:

- `AI_ASSISTED_VIDEO_WORKFLOW.md`: code/ML-assisted workflow and validation commands.
- `prompts/action_potential_psp_video_prompt.md`: topic-specific prompt used to reproduce the draft structure.
- `01_AP_and_PSP/AP_and_PSP_video_marimo.py`: diffable marimo companion to the exploratory Jupyter notebook.
- `PROJECT_HANDOFF_SETUP_AND_CODE_GUIDE.md`: implementation notes, scene list, and render guidance.
- `environment.yml`: conda environment for local rendering and notebook review.

Generated Manim outputs are written to `media/` and are intentionally ignored by git.

### Local Setup

```bash
conda env create -f environment.yml
conda activate comp-neuro-videos
```

### Validate And Render

Compile the main draft:

```bash
python -m py_compile action_potential_psp_video_captioned.py
```

Render a quick preview scene:

```bash
manim -ql action_potential_psp_video_captioned.py OpeningNeuronScene
```

Render the full low-quality draft:

```bash
manim -ql action_potential_psp_video_captioned.py FullActionPotentialVideo
```

Open the marimo notebook:

```bash
marimo edit 01_AP_and_PSP/AP_and_PSP_video_marimo.py
```

## Planned Videos

| Year 1                                  | Year 2                            | Year 3                                | Year 4                   | 
| :-------------------------------------: | :-------------------------------: | :-----------------------------------: | :----------------------: |
| Action and Postsynaptic Potentials      | Ion Currents                      | Learning in Spiking Neural Networks   | Predictive coding        |
| Leaky Integrate-And-Fire Neurons        | Compartmental Models              | Artificial versus Biological Neurons  | Modeling EEG and MEG     |
| Generalized Integrate-And-Fire Neurons  | Simulating Synapses               | Biophysically-detailed Brain Modeling | Modeling fMRI and fNIRS  |
| Hodgkin-Huxley Neurons                  | In Silico Neuromodulation         | Neural Mass Modeling                  | Dynamic Causal Modeling  |
| Phase-plane Analysis of Neural Dynamics |Statistical and Micro-Connectivity | From Neurons to Masses                | Canonical Micro-Circuits |
