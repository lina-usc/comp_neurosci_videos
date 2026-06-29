# Topic-Specific Prompt: Action Potentials And Postsynaptic Potentials

This prompt documents the reproducible AI-assisted request for the current
Action Potentials and Postsynaptic Potentials Manim draft.

```text
You are an expert Manim Community Edition developer and computational
neuroscience educator.

Create a caption-first didactic animation video for the NSF CAREER project
"Developing didactic material to facilitate the dissemination of computational
neuroscience."

Goal:
Create a free, visually appealing educational Manim video explaining action
potentials and postsynaptic potentials in the brain for graduate or advanced
undergraduate students entering computational neuroscience. The video should be
scientifically accurate at an introductory level and understandable without
voice-over.

Audience:
Students who know basic biology and calculus, but may not yet know
electrophysiology.

Learning objectives:
1. Distinguish postsynaptic potentials from action potentials.
2. Explain how EPSPs and IPSPs change membrane voltage.
3. Show how dendrites and soma integrate inputs at the axon hillock.
4. Explain threshold, all-or-none spike generation, and refractory behavior.
5. Connect biological mechanisms to simplified computational models such as
   integrate-and-fire and Hodgkin-Huxley abstractions.

Style and accessibility:
- Use Manim Community Edition.
- Use a clean dark background with consistent colors.
- Use concise captions in a stable bottom safe area.
- The video must be understandable without audio.
- Avoid overcrowding.
- Prefer Text-rendered equations for portability; avoid requiring LaTeX for
  draft renders.
- Build graphics with Manim vector objects.
- Keep captions scientifically careful and avoid implying that one EPSP usually
  causes a spike.

Requested structure:
- Use 10 to 12 modular scenes plus one full-video class.
- Include reusable helper functions for captions, voltage axes, traces, ions,
  channels, neuron diagrams, synapses, myelin, and state panels.
- Include a `SCENE_ORDER` list.
- Include a full continuous class named `FullActionPotentialVideo`.
- Include modular scene classes that can be rendered independently.
- Include a funding acknowledgement scene and a persistent LINA mark if assets
  are available.

Suggested scene sequence:
1. Opening intuition: neurons turn many small inputs into spikes.
2. Neuron input-output: EPSPs and IPSPs arrive on dendrites and soma.
3. Membrane and ions: membrane, Na+, K+, concentration gradients.
4. Resting membrane potential.
5. Depolarization toward threshold.
6. Postsynaptic potential summation.
7. Action potential waveform and channel states.
8. Refractory region and propagation.
9. Myelinated propagation.
10. Computational bridge to simplified models.
11. Closing summary.
12. Funding acknowledgement.

Validation:
- Run `python -m py_compile action_potential_psp_video_captioned.py`.
- Render at least one representative scene at low quality with `manim -ql`.
- Render the full video at low quality if feasible.
```
