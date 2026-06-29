import marimo

__generated_with = "0.13.15"
app = marimo.App()


@app.cell
def __():
    import ast
    from pathlib import Path

    import marimo as mo

    return Path, ast, mo


@app.cell
def __(mo):
    mo.md(
        r"""
        # Action Potentials And Postsynaptic Potentials

        This marimo notebook is the reviewable companion to the original
        exploratory Jupyter notebook. The maintained video draft lives in the
        Manim source file `action_potential_psp_video_captioned.py`; this
        notebook summarizes the workflow, extracts the scene inventory from the
        source code, and lists the validation commands.
        """
    )
    return


@app.cell
def __(Path):
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    SOURCE_FILE = PROJECT_ROOT / "action_potential_psp_video_captioned.py"
    WORKFLOW_FILE = PROJECT_ROOT / "AI_ASSISTED_VIDEO_WORKFLOW.md"
    PROMPT_FILE = PROJECT_ROOT / "prompts" / "action_potential_psp_video_prompt.md"

    return PROJECT_ROOT, PROMPT_FILE, SOURCE_FILE, WORKFLOW_FILE


@app.cell
def __(PROMPT_FILE, SOURCE_FILE, WORKFLOW_FILE, mo):
    mo.md(
        f"""
        ## Review Targets

        - Main video source: `{SOURCE_FILE.name}`
        - Workflow note: `{WORKFLOW_FILE.name}`
        - Topic-specific AI prompt: `{PROMPT_FILE}`
        - Generated media output: `media/` after local rendering, intentionally
          ignored by git
        """
    )
    return


@app.cell
def __(SOURCE_FILE):
    source_text = SOURCE_FILE.read_text(encoding="utf-8")
    return (source_text,)


@app.cell
def __(ast, source_text):
    tree = ast.parse(source_text)

    scene_order = []
    class_names = []
    play_functions = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            class_names.append(node.name)
        if isinstance(node, ast.FunctionDef) and node.name.startswith("play_"):
            play_functions.append(node.name)
        if isinstance(node, ast.Assign):
            target_names = [
                target.id
                for target in node.targets
                if isinstance(target, ast.Name)
            ]
            if "SCENE_ORDER" in target_names and isinstance(node.value, ast.List):
                for elt in node.value.elts:
                    if isinstance(elt, ast.Name):
                        scene_order.append(elt.id)

    scene_classes = [
        name
        for name in class_names
        if name.endswith("Scene") or name == "FullActionPotentialVideo"
    ]

    return play_functions, scene_classes, scene_order


@app.cell
def __(mo, play_functions, scene_classes, scene_order):
    listed_scenes = scene_order or scene_classes
    scenes_markdown = "\n".join(f"- `{name}`" for name in listed_scenes)
    functions_markdown = "\n".join(f"- `{name}`" for name in play_functions)

    mo.md(
        f"""
        ## Scene Inventory

        The source file defines these scene classes:

        {scenes_markdown}

        The animation logic is organized into these reusable scene functions:

        {functions_markdown}
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## Scientific Review Checklist

        - EPSPs and IPSPs are described as graded postsynaptic events, not
          all-or-none spikes.
        - A single EPSP is not presented as usually sufficient to trigger a
          spike.
        - Action potentials are described as thresholded and all-or-none once
          initiated.
        - Na+ influx is associated with depolarization.
        - K+ efflux is associated with repolarization and afterhyperpolarization.
        - Refractory behavior is linked to temporary channel unavailability.
        - Myelin is described as improving speed and energy efficiency through
          saltatory propagation.
        - Computational models are framed as abstractions of mechanisms, not as
          complete biological replicas.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## Local Validation Commands

        Run these from the repository root after activating the conda
        environment in `environment.yml`.

        ```bash
        python -m py_compile action_potential_psp_video_captioned.py
        manim -ql action_potential_psp_video_captioned.py OpeningNeuronScene
        manim -ql action_potential_psp_video_captioned.py FullActionPotentialVideo
        ```

        Generated videos will be written under `media/`, which is ignored by
        git so the PR can stay focused on source code and reviewable workflow
        files.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## Notes On The Jupyter Conversion

        The original Jupyter notebook mixed explanatory markdown, exploratory
        model checks, Manim code, shell magics, and scratch cells. This marimo
        version keeps the reviewable narrative and connects it to the maintained
        source file rather than duplicating stale scratch code.

        To edit this notebook:

        ```bash
        marimo edit 01_AP_and_PSP/AP_and_PSP_video_marimo.py
        ```
        """
    )
    return


if __name__ == "__main__":
    app.run()
