# Prompt Template For New Neuroscience Manim Videos

Use this prompt when you want Codex or another coding assistant to create a new caption-first Manim Community Edition video for a different neuroscience topic. Replace bracketed fields before running it.

```text
You are an expert Manim Community Edition developer and computational neuroscience educator. Create a caption-first didactic animation video for [COURSE_OR_PROJECT_CONTEXT].

Goal:
Create a free, short, visually appealing educational Manim video that explains [TOPIC] for [TARGET_AUDIENCE]. The video should be scientifically accurate at an introductory graduate or advanced undergraduate level. Use a clean dark background, smooth mathematical transitions, vector graphics, glowing traces, minimal but clear text, and pedagogical pacing. Do not copy any proprietary branding, logo, exact visual identity, or narration style.

Important style requirement:
The video must work without recorded voice-over. Use concise on-screen captions as the main explanation. Captions should be clear enough that a viewer can follow the concept silently. Keep diagrams uncluttered and keep captions in a stable bottom-safe area.

Scientific source material:
Use the following as the scientific basis:
- [SOURCE_1: lecture deck, paper, textbook chapter, notes, or URL]
- [SOURCE_2 optional]
- [SOURCE_3 optional]

Topic:
[TOPIC_NAME]

Target audience:
[AUDIENCE_DESCRIPTION]

Learning objectives:
By the end of the video, the viewer should understand:
1. [OBJECTIVE_1]
2. [OBJECTIVE_2]
3. [OBJECTIVE_3]
4. [OBJECTIVE_4]
5. [OBJECTIVE_5]

Video length:
Target [6-10] minutes total.

Scene sequence:
Plan the video before coding. Use [8-12] modular scenes. For each scene, include:
- Approximate duration in comments.
- A short visual objective.
- Caption text that explains the concept without voice-over.
- Optional voice-over narration as comments only.

Required scene outline:
Scene 1: Opening intuition, [30-45] seconds
- Show a strong visual hook for [TOPIC].
- Pose the central question visually.
- Introduce the main variable, mechanism, or computational problem.

Scene 2: Biological or computational setup, [45-60] seconds
- Show the relevant anatomy, circuit, signal, model, or experimental setup.
- Label the main parts with concise labels.
- Avoid overcrowding.

Scene 3: Mechanistic foundation, [60-75] seconds
- Zoom into the key mechanism.
- Use vector graphics, arrows, traces, and simple symbols.
- Keep mathematical notation minimal and readable.

Scene 4: Core dynamics, [60-90] seconds
- Animate the main process over time.
- Synchronize diagrams with a graph, waveform, or state trajectory when useful.

Scene 5: Contrast or failure case, [45-60] seconds
- Show the difference between two related concepts, states, or mechanisms.
- Make the contrast visible, not just textual.

Scene 6: Integration or computation, [60-90] seconds
- Show how local events combine into a larger phenomenon.
- Include summation, feedback, thresholds, recurrence, inference, or dynamics if appropriate.

Scene 7: Mathematical abstraction, [60-90] seconds
- Bridge the biological mechanism to a simplified model.
- Include no more than 1-2 equations.
- Use Text objects for equations unless LaTeX is confirmed available.

Scene 8: Summary and bridge, [30-60] seconds
- Show the complete conceptual pipeline.
- End with one clean final title sentence.

Technical requirements:
- Use Manim Community Edition.
- Generate one standalone Python file named [SCRIPT_NAME].py.
- Include a full continuous class named [FULL_VIDEO_CLASS].
- Include modular scene classes for each section.
- Include reusable helper functions for the repeated visual grammar.
- Use only vector graphics created in Manim unless external assets are explicitly requested.
- Avoid active MathTex/Tex unless the environment has LaTeX installed. Prefer Text for equations in portable drafts.
- Use a bottom caption band or equivalent safe caption system.
- Use camera movements, zoom-ins, transforms, and smooth transitions.
- Do not overcrowd the screen.
- Use consistent colors across the video.

Suggested code architecture:
- Global style constants for colors, frame size, and timing.
- TIME_SCALE or a similar parameter to adjust duration globally.
- caption(), replace_caption(), and side_note() helper functions.
- Helper functions for axes, traces, diagrams, arrows, particles, and repeated components.
- play_scene_name(scene, clear=False) functions for each scene.
- Scene classes that call the corresponding play_* function.
- A full-video class that calls all play_* functions in sequence.
- SCENE_ORDER listing all modular scene names for rendering separately.

Scientific constraints:
- State assumptions explicitly in comments where needed.
- Avoid misleading simplifications.
- Distinguish mechanism from model abstraction.
- Mention scale, units, signs, or limiting cases when important.
- Do not imply a single example is universal unless the source supports it.
- Make any equations dimensionally and conceptually reasonable for the target audience.

Deliverables:
1. Complete Manim Python code.
2. Brief explanation of how to run it.
3. List of dependencies.
4. Notes on adjusting duration, colors, captions, labels, and resolution.
5. Short voice-over script aligned with the scenes, written as comments or markdown.
6. Suggestions for improving the video if recorded narration or sound effects are added later.

Validation requirements:
- Before final response, run:
  python -m py_compile [SCRIPT_NAME].py
- Render at least one representative scene at low quality:
  manim -ql [SCRIPT_NAME].py [ONE_SCENE_CLASS]
- If feasible, render the full video at low quality:
  manim -ql [SCRIPT_NAME].py [FULL_VIDEO_CLASS]
- Report exactly what passed and what was not validated.

Before coding:
1. Inspect the source material if provided as a local file.
2. Plan the scene sequence and timing.
3. Then generate the full code.
```

## Optional Topic-Specific Add-Ons

Use these additions when relevant.

### Synapses And Plasticity

Add learning objectives about receptor types, short-term plasticity, long-term potentiation/depression, spike-timing-dependent plasticity, and the difference between biological plasticity and optimization in artificial neural networks.

Suggested colors:
- Presynaptic spike: cyan
- Calcium: yellow
- AMPA/NMDA currents: green and purple
- Potentiation: bright green
- Depression: magenta/red

### Neural Coding

Add scenes for rate coding, temporal coding, population coding, tuning curves, noise, decoding, and uncertainty.

Suggested visuals:
- Raster plots
- Peristimulus time histograms
- Tuning curves
- Population activity vectors
- Decoder readout

### Hodgkin-Huxley Or Conductance-Based Models

Add explicit gating variables, conductances, reversal potentials, and current balance.

Keep equations readable:
- C dV/dt = I - g_Na m^3 h (V - E_Na) - g_K n^4 (V - E_K) - g_L (V - E_L)
- Show this as a conceptual model, not a full derivation unless requested.

### Bayesian Or Inference Topics

Add constraints:
- Define random variables, observations, parameters, likelihood, prior, posterior, and units.
- Make array shapes and dimensions explicit in comments.
- Avoid silent broadcasting or ambiguous notation.
- Validate toy numerical examples if code includes simulation.

## Recommended Follow-Up Request After Code Generation

After the first script is generated, ask:

```text
Now inspect the rendered low-quality preview for alignment, caption clarity, scientific accuracy, and overcrowding. Create a separate improved script if needed, and validate it with py_compile plus a low-quality full render.
```

