"""
action_potential_psp_video_captioned.py

Manim Community Edition project for ED1:
"Action potentials and postsynaptic potentials in the brain."

The file contains 12 modular scene classes requested in the prompt plus an
optional FullActionPotentialVideo class that plays all sections sequentially.
All graphics are vector objects built in Manim. No external images are used.
Equations are rendered with Text rather than MathTex, so a LaTeX installation
is not required for draft rendering.

Approximate total running time when rendered as FullActionPotentialVideo:
about 8-10 minutes, depending on local render settings and frame rate.

Quick render examples:
    manim -pqh action_potential_psp_video_captioned.py OpeningNeuronScene
    manim -pqh action_potential_psp_video_captioned.py FullActionPotentialVideo

Render all modular scenes separately:
    manim -qh action_potential_psp_video_captioned.py OpeningNeuronScene NeuronInputOutputScene MembraneIonScene RestingPotentialScene DepolarizationScene PostsynapticPotentialScene ActionPotentialScene RefractoryPropagationScene MyelinatedPropagationScene ComputationalBridgeScene ClosingSummaryScene FundingAcknowledgementScene

For a draft render, replace -qh by -ql.
"""

from __future__ import annotations

import textwrap
from math import exp, log
from pathlib import Path
from typing import Callable, Iterable, List, Sequence, Tuple

import numpy as np
from manim import *


# -----------------------------------------------------------------------------
# Global style
# -----------------------------------------------------------------------------

DARK_BG = "#08111F"
TEXT_COLOR = "#EAF2FF"
DIM_TEXT = "#9AA8BF"
MEMBRANE = "#5F6F8A"
MEMBRANE_FILL = "#24314A"
SOMA_COLOR = "#2B6C93"
DENDRITE_COLOR = "#65C5E8"
AXON_COLOR = "#D6E4F0"
NA_COLOR = "#F6A928"       # warm yellow-orange
K_COLOR = "#7E6BE8"        # purple/blue
EPSP_COLOR = "#41E6B3"     # green/cyan
IPSP_COLOR = "#F25F9B"     # red/magenta
AP_COLOR = "#25D7FF"       # bright cyan/blue
THRESHOLD_COLOR = "#FFB000"
MYELIN_COLOR = "#D7D2B3"
NODE_COLOR = "#25D7FF"
PUMP_COLOR = "#8FC7FF"
REST_COLOR = "#91A2BA"
INACTIVE_COLOR = "#FF6B6B"
FINAL_BG = "#E6E8EB"
FINAL_TEXT_COLOR = "#18212D"
FINAL_MUTED_TEXT_COLOR = "#5A6573"
PROFESSIONAL_FONT = "Arial"

config.background_color = DARK_BG

DEFAULT_FRAME_WIDTH = 14.222222
DEFAULT_FRAME_HEIGHT = 8.0

FRAME_MARGIN = 0.35
TOP_SAFE_Y = DEFAULT_FRAME_HEIGHT / 2 - FRAME_MARGIN
BOTTOM_SAFE_Y = -DEFAULT_FRAME_HEIGHT / 2 + FRAME_MARGIN
LEFT_SAFE_X = -DEFAULT_FRAME_WIDTH / 2 + FRAME_MARGIN
RIGHT_SAFE_X = DEFAULT_FRAME_WIDTH / 2 - FRAME_MARGIN

TITLE_SAFE_BUFF = 0.28
CAPTION_SAFE_BUFF = 0.18
BRANDING_SAFE_BUFF = 0.16
CONTENT_TOP_Y = 2.55
CONTENT_BOTTOM_Y = -2.42
BRANDING_LEFT_X = 5.75
BRANDING_BOTTOM_Y = 3.08

CAPTION_WIDTH = 12.20
CAPTION_MAX_CHARS = 64
CAPTION_MAX_HEIGHT = 1.42
CAPTION_PANEL_BOTTOM_BUFF = 0.14
TITLE_MAX_WIDTH = 10.65

ASSET_DIR = Path(__file__).resolve().parent / "assets"
LINA_LOGO_PATH = str(ASSET_DIR / "lina_logo.png")
NSF_LOGO_PATH = str(ASSET_DIR / "NSF.png")
USC_LOGO_PATH = str(ASSET_DIR / "USC.png")

CREDIT_LINE = "Ronick Saraswat, Bahar Sert and Dr. Christian O'Reilly"
ACKNOWLEDGEMENT_TEXT = (
    "The creation of this video was made possible thanks to the support from "
    "NSF (CAREER Award #2437304; PI: C. O'Reilly)."
)
ACKNOWLEDGEMENT_DURATION = 17.0

# Adjust this to globally speed up or slow down the didactic pacing.
# TIME_SCALE = 1.0 gives a short storyboard render; 4.2 targets roughly 8 minutes.
TIME_SCALE = 4.2
EARLY_TIME_SCALE = 2.80


def rt(seconds: float) -> float:
    """Scaled run time / wait time helper."""
    return seconds * TIME_SCALE


def ert(seconds: float) -> float:
    """Faster timing helper for the first six cleanup-focused scenes."""
    return seconds * EARLY_TIME_SCALE


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

def reset_camera(scene: MovingCameraScene) -> None:
    """Return the moving camera frame to the default full-frame view."""
    scene.camera.frame.move_to(ORIGIN)
    scene.camera.frame.set(width=DEFAULT_FRAME_WIDTH)
    ensure_branding(scene)


def clear_scene(scene: Scene, run_time: float = 0.55) -> None:
    """Fade out all visible mobjects and clear the scene."""
    branding = getattr(scene, "_branding", None)
    mobs = [mob for mob in scene.mobjects if mob is not branding]
    if mobs:
        scene.play(*[FadeOut(mob) for mob in mobs], run_time=run_time)
    scene.clear()
    if branding is not None:
        scene.add(branding)
        scene.add_foreground_mobjects(branding)


def text_label(text: str, font_size: int = 28, color: str = TEXT_COLOR) -> Text:
    return Text(text, font_size=font_size, color=color)


def fit_to_width(mobject: Mobject, max_width: float) -> Mobject:
    """Scale a mobject down if it exceeds a maximum width."""
    if mobject.width > max_width:
        mobject.scale_to_fit_width(max_width)
    return mobject


def fit_to_height(mobject: Mobject, max_height: float) -> Mobject:
    """Scale a mobject down if it exceeds a maximum height."""
    if mobject.height > max_height:
        mobject.scale_to_fit_height(max_height)
    return mobject


def fit_to_box(mobject: Mobject, max_width: float, max_height: float) -> Mobject:
    """Scale a mobject down to fit inside a rectangular safe box."""
    if mobject.width > max_width:
        mobject.scale_to_fit_width(max_width)
    if mobject.height > max_height:
        mobject.scale_to_fit_height(max_height)
    return mobject


def place_in_box(mobject: Mobject, center: np.ndarray, max_width: float, max_height: float) -> Mobject:
    """Fit a mobject in a named visual zone and move it to that zone's center."""
    fit_to_box(mobject, max_width, max_height)
    mobject.move_to(center)
    return keep_inside_frame(mobject)


def make_content_card(
    mobject: Mobject,
    padding: float = 0.20,
    stroke_color: str = DIM_TEXT,
    fill_color: str = "#07101C",
    fill_opacity: float = 0.34,
) -> VGroup:
    """Give dense text or figures a subtle boundary without changing content."""
    card = SurroundingRectangle(
        mobject,
        buff=padding,
        color=stroke_color,
        fill_color=fill_color,
        fill_opacity=fill_opacity,
        stroke_width=1.4,
        corner_radius=0.12,
    )
    return VGroup(card, mobject)


def layout_two_column(
    left_group: Mobject,
    right_group: Mobject,
    left_center: np.ndarray = LEFT * 3.25,
    right_center: np.ndarray = RIGHT * 3.25,
    left_width: float = 5.7,
    right_width: float = 5.7,
    max_height: float = 3.8,
) -> VGroup:
    """Place two content columns inside the title/caption-safe area."""
    place_in_box(left_group, left_center, left_width, max_height)
    place_in_box(right_group, right_center, right_width, max_height)
    return VGroup(left_group, right_group)


def layout_three_row(
    top_group: Mobject,
    middle_group: Mobject,
    bottom_group: Mobject,
    top_center: np.ndarray = UP * 2.18,
    middle_center: np.ndarray = UP * 0.62,
    bottom_center: np.ndarray = DOWN * 1.38,
) -> VGroup:
    """Place three stacked content rows with conservative bounds."""
    place_in_box(top_group, top_center, 11.5, 0.72)
    place_in_box(middle_group, middle_center, 11.6, 2.5)
    place_in_box(bottom_group, bottom_center, 11.4, 1.9)
    return VGroup(top_group, middle_group, bottom_group)


def fit_group_to_content_area(group: Mobject) -> Mobject:
    """Fit a group between the title and caption zones."""
    return fit_to_box(group, RIGHT_SAFE_X - LEFT_SAFE_X, CONTENT_TOP_Y - CONTENT_BOTTOM_Y)


def reserve_title_caption_space(group: Mobject, title: Mobject, cap: Mobject) -> Mobject:
    """Apply the common title, caption, frame, and branding constraints."""
    fit_group_to_content_area(group)
    move_below_title(group, title)
    move_above_caption(group, cap)
    avoid_branding_area(group)
    return keep_inside_frame(group)


def keep_inside_frame(mobject: Mobject, buff: float = FRAME_MARGIN) -> Mobject:
    """Shift a mobject back inside the visible frame with a consistent margin."""
    left = -DEFAULT_FRAME_WIDTH / 2 + buff
    right = DEFAULT_FRAME_WIDTH / 2 - buff
    bottom = -DEFAULT_FRAME_HEIGHT / 2 + buff
    top = DEFAULT_FRAME_HEIGHT / 2 - buff

    shift = np.zeros(3)
    if mobject.get_left()[0] < left:
        shift[0] = left - mobject.get_left()[0]
    if mobject.get_right()[0] > right:
        shift[0] = right - mobject.get_right()[0]
    if mobject.get_bottom()[1] < bottom:
        shift[1] = bottom - mobject.get_bottom()[1]
    if mobject.get_top()[1] > top:
        shift[1] = top - mobject.get_top()[1]
    if np.any(shift):
        mobject.shift(shift)
    return mobject


def caption_top_y(caption_height: float = CAPTION_MAX_HEIGHT) -> float:
    return -DEFAULT_FRAME_HEIGHT / 2 + CAPTION_PANEL_BOTTOM_BUFF + caption_height


def avoid_caption_area(mobject: Mobject, caption_height: float = CAPTION_MAX_HEIGHT, buff: float = CAPTION_SAFE_BUFF) -> Mobject:
    """Keep content above the reserved bottom caption band."""
    min_bottom = caption_top_y(caption_height) + buff
    if mobject.get_bottom()[1] < min_bottom:
        mobject.shift(UP * (min_bottom - mobject.get_bottom()[1]))
    return keep_inside_frame(mobject)


def move_below_title(mobject: Mobject, title: Mobject, buff: float = TITLE_SAFE_BUFF) -> Mobject:
    """Keep content below a title group."""
    max_top = title.get_bottom()[1] - buff
    if mobject.get_top()[1] > max_top:
        mobject.shift(DOWN * (mobject.get_top()[1] - max_top))
    return keep_inside_frame(mobject)


def move_above_caption(mobject: Mobject, cap: Mobject, buff: float = CAPTION_SAFE_BUFF) -> Mobject:
    """Keep content above the actual caption panel."""
    panel = getattr(cap, "panel", cap)
    min_bottom = panel.get_top()[1] + buff
    if mobject.get_bottom()[1] < min_bottom:
        mobject.shift(UP * (min_bottom - mobject.get_bottom()[1]))
    return keep_inside_frame(mobject)


def avoid_branding_area(mobject: Mobject, buff: float = BRANDING_SAFE_BUFF) -> Mobject:
    """Move upper-right content away from the persistent LINA mark."""
    in_brand_x = mobject.get_right()[0] > BRANDING_LEFT_X - buff
    in_brand_y = mobject.get_top()[1] > BRANDING_BOTTOM_Y - buff
    if in_brand_x and in_brand_y:
        mobject.shift(LEFT * (mobject.get_right()[0] - (BRANDING_LEFT_X - buff)))
    return keep_inside_frame(mobject)


def add_safe_title(scene: Scene, title_group: Mobject) -> Mobject:
    """Add a title that respects the top title zone and branding zone."""
    fit_to_box(title_group, TITLE_MAX_WIDTH, TOP_SAFE_Y - CONTENT_TOP_Y + 0.35)
    title_group.to_edge(UP, buff=TITLE_SAFE_BUFF)
    avoid_branding_area(title_group)
    scene.add(title_group)
    return title_group


def arrange_cleanly(
    group: VGroup,
    direction: np.ndarray = RIGHT,
    buff: float = 0.35,
    max_width: float | None = None,
    max_height: float | None = None,
) -> VGroup:
    """Arrange and optionally scale a group to a maximum review-safe box."""
    group.arrange(direction, buff=buff)
    if max_width is not None or max_height is not None:
        fit_to_box(group, max_width or group.width, max_height or group.height)
    return group


def make_branding() -> Group:
    """Small persistent LINA mark for the upper-right corner."""
    logo = ImageMobject(LINA_LOGO_PATH)
    logo.scale_to_fit_width(0.62)
    logo.set_opacity(1.0)
    logo_backing = RoundedRectangle(
        width=logo.width + 0.14,
        height=logo.height + 0.14,
        corner_radius=0.06,
        stroke_width=0,
        fill_color=WHITE,
        fill_opacity=0.98,
    ).move_to(logo)

    branding = Group(logo_backing, logo).to_corner(UR, buff=BRANDING_SAFE_BUFF)
    branding.set_z_index(100)
    return branding


def ensure_branding(scene: Scene) -> None:
    """Keep the LINA mark available after scene clears in the full render."""
    existing = getattr(scene, "_branding", None)
    if existing is not None and existing in scene.mobjects:
        scene.add_foreground_mobjects(existing)
        return

    branding = existing or make_branding()
    scene._branding = branding
    scene.add(branding)
    scene.add_foreground_mobjects(branding)


def wrap_caption_text(text: str, max_chars: int = CAPTION_MAX_CHARS) -> str:
    """Wrap a caption to fit the bottom safe area."""
    chunks = []
    for paragraph in text.split("\n"):
        chunks.extend(textwrap.wrap(paragraph, width=max_chars) or [""])
    return "\n".join(chunks)


def caption(text: str, font_size: int = 28, accent_color: str = AP_COLOR) -> VGroup:
    """Bottom caption band for caption-first teaching videos."""
    wrapped = wrap_caption_text(text, max_chars=CAPTION_MAX_CHARS)
    txt = Text(wrapped, font_size=min(font_size, 26), color=TEXT_COLOR, line_spacing=0.96)
    fit_to_box(txt, CAPTION_WIDTH - 0.62, CAPTION_MAX_HEIGHT - 0.34)
    height = min(CAPTION_MAX_HEIGHT, max(0.88, txt.height + 0.32))
    panel = RoundedRectangle(
        width=CAPTION_WIDTH,
        height=height,
        corner_radius=0.12,
        color=accent_color,
        fill_color="#07101C",
        fill_opacity=0.90,
        stroke_width=1.8,
        stroke_opacity=0.85,
    ).to_edge(DOWN, buff=CAPTION_PANEL_BOTTOM_BUFF)
    txt.move_to(panel.get_center())
    accent = Rectangle(
        width=0.07,
        height=height * 0.72,
        color=accent_color,
        fill_color=accent_color,
        fill_opacity=1,
        stroke_width=0,
    ).next_to(panel, LEFT, buff=-0.17)
    group = VGroup(panel, accent, txt)
    group.panel = panel
    group.caption_text = txt
    group.set_z_index(30)
    return group


def replace_caption(
    scene: Scene,
    old_caption: VGroup,
    text: str,
    accent_color: str = AP_COLOR,
    run_time: float = 0.45,
    time_fn: Callable[[float], float] = rt,
) -> VGroup:
    """Replace a caption band while keeping timing scaled with the scene."""
    new_caption = caption(text, accent_color=accent_color)
    scene.play(ReplacementTransform(old_caption, new_caption), run_time=time_fn(run_time))
    return new_caption


def side_note(text: str, color: str = TEXT_COLOR, font_size: int = 21, max_chars: int = 36) -> Text:
    """Compact wrapped annotation for side panels."""
    note = Text(wrap_caption_text(text, max_chars=max_chars), font_size=font_size, color=color, line_spacing=0.82)
    if note.width > 3.7:
        note.scale_to_fit_width(3.7)
    return note


def section_title(title: str, subtitle: str | None = None) -> VGroup:
    title_mob = Text(title, font_size=38, color=TEXT_COLOR, weight="BOLD")
    if subtitle is None:
        group = VGroup(title_mob)
        fit_to_width(group, TITLE_MAX_WIDTH)
        group.to_edge(UP, buff=TITLE_SAFE_BUFF)
        return avoid_branding_area(group)
    sub = Text(subtitle, font_size=24, color=DIM_TEXT)
    group = VGroup(title_mob, sub).arrange(DOWN, buff=0.08)
    fit_to_width(group, TITLE_MAX_WIDTH)
    group.to_edge(UP, buff=TITLE_SAFE_BUFF)
    return avoid_branding_area(group)


def soft_glow(mobject: VMobject, color: str, layers: int = 4, max_width: float = 14) -> VGroup:
    """Create a vector glow by stacking translucent copies behind an object."""
    copies = VGroup()
    for i in range(layers, 0, -1):
        copy = mobject.copy()
        copy.set_stroke(color=color, width=max_width * i / layers, opacity=0.08 * i)
        copy.set_fill(opacity=0)
        copies.add(copy)
    return copies


def make_voltage_axes(
    width: float = 5.0,
    height: float = 2.7,
    x_range: Sequence[float] = (0, 1, 0.25),
    y_range: Sequence[float] = (-90, 45, 30),
    include_labels: bool = True,
) -> VGroup:
    axes = Axes(
        x_range=list(x_range),
        y_range=list(y_range),
        x_length=width,
        y_length=height,
        tips=False,
        axis_config={"color": DIM_TEXT, "stroke_width": 2, "include_numbers": False},
    )
    group = VGroup(axes)
    if include_labels:
        y_lab = Text("V_m", font_size=22, color=TEXT_COLOR).next_to(axes.y_axis, UP, buff=0.08)
        x_lab = Text("time", font_size=18, color=DIM_TEXT).next_to(axes.x_axis, RIGHT, buff=0.08)
        group.add(y_lab, x_lab)
    group.axes = axes
    return group


def horizontal_voltage_line(
    axes: Axes,
    y: float,
    color: str,
    label: str | None = None,
    dashed: bool = True,
    stroke_width: float = 2.0,
) -> VGroup:
    x_min, x_max = axes.x_range[0], axes.x_range[1]
    if dashed:
        line = DashedLine(axes.c2p(x_min, y), axes.c2p(x_max, y), color=color, stroke_width=stroke_width)
    else:
        line = Line(axes.c2p(x_min, y), axes.c2p(x_max, y), color=color, stroke_width=stroke_width)
    group = VGroup(line)
    if label is not None:
        lab = Text(label, font_size=16, color=color).next_to(line, RIGHT, buff=0.08)
        group.add(lab)
    return group


def smooth_step(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3 - 2 * x)


def psp_kernel(
    t: float,
    onset: float,
    amplitude: float,
    tau_rise: float = 0.035,
    tau_decay: float = 0.22,
) -> float:
    """Difference-of-exponentials PSP kernel, scaled to peak at amplitude."""
    if t < onset:
        return 0.0
    x = t - onset
    if tau_decay <= tau_rise:
        return amplitude * exp(-x / tau_decay)
    raw = exp(-x / tau_decay) - exp(-x / tau_rise)
    x_peak = (tau_rise * tau_decay / (tau_decay - tau_rise)) * log(tau_decay / tau_rise)
    peak = exp(-x_peak / tau_decay) - exp(-x_peak / tau_rise)
    return amplitude * raw / peak


def psp_voltage(
    t: float,
    events: Sequence[Tuple[float, float]],
    rest: float = -70.0,
    tau_rise: float = 0.035,
    tau_decay: float = 0.22,
) -> float:
    return rest + sum(psp_kernel(t, onset, amp, tau_rise, tau_decay) for onset, amp in events)


def action_potential_voltage(t: float) -> float:
    """Canonical introductory action potential waveform on t in [0, 1]."""
    if t < 0.14:
        return -70.0
    if t < 0.25:
        return -70.0 + 15.0 * smooth_step((t - 0.14) / 0.11)  # to threshold
    if t < 0.40:
        return -55.0 + 95.0 * smooth_step((t - 0.25) / 0.15)  # rising phase
    if t < 0.58:
        return 40.0 - 115.0 * smooth_step((t - 0.40) / 0.18)  # falling phase
    if t < 0.73:
        return -75.0 - 10.0 * smooth_step((t - 0.58) / 0.15)  # afterhyperpolarization
    if t < 0.90:
        return -85.0 + 15.0 * smooth_step((t - 0.73) / 0.17)  # recovery
    return -70.0


def make_trace_from_function(
    axes: Axes,
    fn: Callable[[float], float],
    t_min: float = 0.0,
    t_max: float = 1.0,
    n: int = 240,
    color: str = AP_COLOR,
    stroke_width: float = 4.0,
) -> VMobject:
    ts = np.linspace(t_min, t_max, n)
    points = [axes.c2p(float(t), float(fn(float(t)))) for t in ts]
    curve = VMobject(color=color, stroke_width=stroke_width)
    curve.set_points_smoothly(points)
    return curve


def plot_psps(
    axes: Axes,
    events: Sequence[Tuple[float, float]],
    rest: float = -70.0,
    color: str = EPSP_COLOR,
    t_min: float = 0.0,
    t_max: float = 1.0,
    stroke_width: float = 4.0,
) -> VMobject:
    return make_trace_from_function(
        axes,
        lambda t: psp_voltage(t, events, rest=rest),
        t_min=t_min,
        t_max=t_max,
        color=color,
        stroke_width=stroke_width,
    )


def plot_action_potential_waveform(
    axes: Axes,
    color: str = AP_COLOR,
    stroke_width: float = 4.5,
    t_min: float = 0.0,
    t_max: float = 1.0,
) -> VMobject:
    return make_trace_from_function(
        axes,
        action_potential_voltage,
        t_min=t_min,
        t_max=t_max,
        color=color,
        stroke_width=stroke_width,
        n=300,
    )


def ion_particle(label: str, color: str, radius: float = 0.13, text_color: str = DARK_BG) -> VGroup:
    circle = Circle(radius=radius, color=color, fill_color=color, fill_opacity=0.92, stroke_width=1.5)
    txt = Text(label, font_size=max(12, int(80 * radius)), color=text_color).move_to(circle)
    return VGroup(circle, txt)


def random_ions(
    label: str,
    color: str,
    count: int,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    seed: int = 1,
    radius: float = 0.12,
) -> VGroup:
    rng = np.random.default_rng(seed)
    ions = VGroup()
    for _ in range(count):
        ion = ion_particle(label, color, radius=radius, text_color=DARK_BG if label == "Na+" else WHITE)
        x = rng.uniform(x_range[0], x_range[1])
        y = rng.uniform(y_range[0], y_range[1])
        ion.move_to([x, y, 0])
        ions.add(ion)
    return ions


def create_membrane_patch(
    width: float = 7.4,
    center: np.ndarray = ORIGIN,
    thickness: float = 0.55,
    lipid_count: int = 30,
) -> VGroup:
    """Stylized phospholipid bilayer."""
    group = VGroup()
    xs = np.linspace(-width / 2, width / 2, lipid_count)
    top_y = thickness / 2
    bottom_y = -thickness / 2
    for x in xs:
        top = Circle(radius=0.065, color=MEMBRANE, fill_color=MEMBRANE, fill_opacity=0.95, stroke_width=1)
        bottom = top.copy()
        top.move_to(center + np.array([x, top_y, 0]))
        bottom.move_to(center + np.array([x, bottom_y, 0]))
        tail = Line(
            center + np.array([x, top_y - 0.055, 0]),
            center + np.array([x, bottom_y + 0.055, 0]),
            color=MEMBRANE,
            stroke_width=1.4,
            stroke_opacity=0.5,
        )
        group.add(tail, top, bottom)
    mid = Rectangle(width=width + 0.15, height=thickness * 0.8, stroke_opacity=0, fill_color=MEMBRANE_FILL, fill_opacity=0.22).move_to(center)
    group.add(mid)
    return group


def draw_ion_channel(
    center: np.ndarray = ORIGIN,
    height: float = 0.95,
    width: float = 0.42,
    color: str = K_COLOR,
    label: str | None = None,
    state: str = "open",
) -> VGroup:
    """Draw a simplified ion channel. state: open, closed, inactive."""
    group = VGroup()
    pore_left = RoundedRectangle(
        width=width * 0.34,
        height=height,
        corner_radius=0.05,
        color=color,
        fill_color=color,
        fill_opacity=0.28,
        stroke_width=2.0,
    ).move_to(center + LEFT * width * 0.23)
    pore_right = pore_left.copy().move_to(center + RIGHT * width * 0.23)
    group.add(pore_left, pore_right)
    if state == "closed":
        gate = Line(center + LEFT * width * 0.42, center + RIGHT * width * 0.42, color=color, stroke_width=4)
        group.add(gate)
    elif state == "inactive":
        plug = Circle(radius=0.11, color=INACTIVE_COLOR, fill_color=INACTIVE_COLOR, fill_opacity=0.92, stroke_width=1.5).move_to(center)
        cross = VGroup(
            Line(center + 0.08 * (LEFT + UP), center + 0.08 * (RIGHT + DOWN), color=DARK_BG, stroke_width=2),
            Line(center + 0.08 * (LEFT + DOWN), center + 0.08 * (RIGHT + UP), color=DARK_BG, stroke_width=2),
        )
        group.add(plug, cross)
    if label is not None:
        lab = Text(label, font_size=15, color=TEXT_COLOR).next_to(group, DOWN, buff=0.08)
        group.add(lab)
    return group


def current_arrow(start: np.ndarray, end: np.ndarray, color: str, label: str | None = None) -> VGroup:
    arr = Arrow(start, end, buff=0.02, color=color, stroke_width=4, max_tip_length_to_length_ratio=0.18)
    group = VGroup(arr)
    if label:
        group.add(Text(label, font_size=18, color=color).next_to(arr, RIGHT, buff=0.08))
    return group


def create_stylized_neuron(
    scale: float = 1.0,
    center: np.ndarray = ORIGIN,
    with_labels: bool = False,
) -> VGroup:
    """Create a stylized neuron with dendrites, soma, hillock, axon, terminals."""
    soma = Ellipse(width=1.15, height=0.95, color=DENDRITE_COLOR, stroke_width=3, fill_color=SOMA_COLOR, fill_opacity=0.55)
    soma.move_to(center)
    nucleus = Circle(radius=0.18, color=TEXT_COLOR, fill_color=TEXT_COLOR, fill_opacity=0.18, stroke_opacity=0.7).move_to(center + 0.08 * LEFT)

    dendrites = VGroup()
    branch_specs = [
        ([-0.45, 0.22, 0], [-1.15, 1.05, 0], [-2.15, 1.35, 0], [-2.95, 1.65, 0]),
        ([-0.55, 0.05, 0], [-1.35, 0.35, 0], [-2.40, 0.25, 0], [-3.25, 0.50, 0]),
        ([-0.45, -0.15, 0], [-1.35, -0.60, 0], [-2.35, -0.88, 0], [-3.10, -1.20, 0]),
        ([-0.05, 0.45, 0], [-0.35, 1.10, 0], [-0.85, 1.62, 0], [-1.10, 2.10, 0]),
        ([-0.08, -0.43, 0], [-0.55, -1.10, 0], [-1.05, -1.62, 0], [-1.42, -2.05, 0]),
    ]
    for s, h1, h2, e in branch_specs:
        curve = CubicBezier(center + np.array(s), center + np.array(h1), center + np.array(h2), center + np.array(e))
        curve.set_stroke(DENDRITE_COLOR, width=3.0, opacity=0.9)
        dendrites.add(curve)
        # small side twigs
        end = center + np.array(e)
        vec = end - center
        norm = np.linalg.norm(vec)
        direction = vec / norm if norm > 1e-8 else np.array([1.0, 0.0, 0.0])
        perp = np.array([-direction[1], direction[0], 0])
        for sign in (-1, 1):
            twig = Line(end - direction * 0.42, end - direction * 0.08 + sign * perp * 0.32, color=DENDRITE_COLOR, stroke_width=2.3, stroke_opacity=0.75)
            dendrites.add(twig)

    hillock = Polygon(
        center + np.array([0.53, 0.26, 0]),
        center + np.array([0.98, 0.12, 0]),
        center + np.array([0.98, -0.12, 0]),
        center + np.array([0.53, -0.26, 0]),
        color=THRESHOLD_COLOR,
        fill_color=THRESHOLD_COLOR,
        fill_opacity=0.35,
        stroke_width=2.5,
    )
    axon = CubicBezier(center + np.array([0.95, 0, 0]), center + np.array([2.0, 0.18, 0]), center + np.array([3.15, -0.18, 0]), center + np.array([4.2, 0, 0]))
    axon.set_stroke(AXON_COLOR, width=4.0, opacity=0.95)

    terminals = VGroup()
    terminal_start = center + np.array([4.2, 0, 0])
    for dy in (-0.55, 0.0, 0.55):
        term = CubicBezier(terminal_start, terminal_start + RIGHT * 0.4, terminal_start + RIGHT * 0.65 + UP * dy, terminal_start + RIGHT * 1.0 + UP * dy)
        term.set_stroke(AXON_COLOR, width=3.0, opacity=0.9)
        knob = Circle(radius=0.12, color=AXON_COLOR, fill_color=AXON_COLOR, fill_opacity=0.9).move_to(terminal_start + RIGHT * 1.05 + UP * dy)
        terminals.add(term, knob)

    neuron = VGroup(dendrites, soma, nucleus, hillock, axon, terminals)
    neuron.scale(scale, about_point=center)

    neuron.dendrites = dendrites
    neuron.soma = soma
    neuron.hillock = hillock
    neuron.axon = axon
    neuron.terminals = terminals

    if with_labels:
        labels = VGroup(
            Text("dendrites", font_size=20, color=DENDRITE_COLOR).next_to(dendrites, LEFT, buff=0.1),
            Text("soma", font_size=20, color=TEXT_COLOR).next_to(soma, UP, buff=0.1),
            Text("axon hillock", font_size=18, color=THRESHOLD_COLOR).next_to(hillock, DOWN, buff=0.15),
            Text("axon", font_size=20, color=AXON_COLOR).next_to(axon, UP, buff=0.15),
            Text("terminals", font_size=18, color=AXON_COLOR).next_to(terminals, RIGHT, buff=0.1),
        )
        neuron.add(labels)
        neuron.labels = labels
    return neuron


def make_synapse(position: np.ndarray = ORIGIN, scale: float = 1.0) -> VGroup:
    terminal = Circle(radius=0.36, color=AXON_COLOR, fill_color=AXON_COLOR, fill_opacity=0.22, stroke_width=2.5).move_to(position + UP * 0.45)
    cleft = DashedLine(position + LEFT * 0.55, position + RIGHT * 0.55, color=DIM_TEXT, stroke_width=1.5)
    spine = RoundedRectangle(width=1.05, height=0.32, corner_radius=0.12, color=DENDRITE_COLOR, fill_color=DENDRITE_COLOR, fill_opacity=0.18, stroke_width=2).move_to(position + DOWN * 0.35)
    receptors = VGroup()
    for x in np.linspace(-0.35, 0.35, 4):
        receptors.add(draw_ion_channel(position + DOWN * 0.17 + RIGHT * x, height=0.35, width=0.16, color=EPSP_COLOR, state="closed"))
    vesicles = VGroup(*[Circle(radius=0.045, color=EPSP_COLOR, fill_color=EPSP_COLOR, fill_opacity=0.9).move_to(terminal.get_center() + np.array([x, y, 0])) for x, y in [(-0.12, 0.05), (0.10, 0.08), (0.02, -0.09)]])
    syn = VGroup(terminal, cleft, spine, receptors, vesicles).scale(scale, about_point=position)
    syn.terminal = terminal
    syn.vesicles = vesicles
    syn.receptors = receptors
    return syn


def mini_bar(label: str, color: str, outside: float, inside: float) -> VGroup:
    """Tiny concentration intuition bars."""
    title = Text(label, font_size=20, color=color)
    outside_bar = Rectangle(width=0.22, height=outside, color=color, fill_color=color, fill_opacity=0.65, stroke_width=0).align_to(ORIGIN, DOWN)
    inside_bar = Rectangle(width=0.22, height=inside, color=color, fill_color=color, fill_opacity=0.65, stroke_width=0).align_to(ORIGIN, DOWN)
    out_lab = Text("out", font_size=13, color=DIM_TEXT).next_to(outside_bar, DOWN, buff=0.05)
    in_lab = Text("in", font_size=13, color=DIM_TEXT).next_to(inside_bar, DOWN, buff=0.05)
    bars = VGroup(VGroup(outside_bar, out_lab), VGroup(inside_bar, in_lab)).arrange(RIGHT, buff=0.18, aligned_edge=DOWN)
    return VGroup(title, bars).arrange(DOWN, buff=0.08)


def draw_myelin_and_nodes(
    start: np.ndarray = LEFT * 5,
    end: np.ndarray = RIGHT * 5,
    node_count: int = 6,
    y: float | None = None,
) -> VGroup:
    if y is None:
        y = float(start[1])
    start_x = float(start[0])
    end_x = float(end[0])
    axon = Line([start_x, y, 0], [end_x, y, 0], color=AXON_COLOR, stroke_width=5, stroke_opacity=0.75)
    xs = np.linspace(start_x, end_x, node_count)
    myelin = VGroup()
    for left_x, right_x in zip(xs[:-1], xs[1:]):
        seg_width = (right_x - left_x) * 0.68
        mid = (left_x + right_x) / 2
        sheath = RoundedRectangle(
            width=seg_width,
            height=0.62,
            corner_radius=0.18,
            color=MYELIN_COLOR,
            fill_color=MYELIN_COLOR,
            fill_opacity=0.82,
            stroke_width=1.5,
        ).move_to([mid, y, 0])
        myelin.add(sheath)
    nodes = VGroup()
    for x in xs:
        node = Circle(radius=0.095, color=NODE_COLOR, fill_color=NODE_COLOR, fill_opacity=0.95).move_to([x, y, 0])
        nodes.add(node)
    group = VGroup(axon, myelin, nodes)
    group.axon = axon
    group.myelin = myelin
    group.nodes = nodes
    return group


def make_spike_marker(color: str = AP_COLOR, radius: float = 0.18) -> VGroup:
    dot = Circle(radius=radius, color=color, fill_color=color, fill_opacity=0.96, stroke_width=2)
    glow = soft_glow(dot, color, layers=4, max_width=16)
    return VGroup(glow, dot)


def make_channel_panel(na_state: str, k_state: str, panel_label: str = "") -> VGroup:
    membrane = create_membrane_patch(width=3.5, lipid_count=16)
    na = draw_ion_channel(LEFT * 0.75, color=NA_COLOR, state=na_state, label="Na+ gate")
    k = draw_ion_channel(RIGHT * 0.75, color=K_COLOR, state=k_state, label="K+ gate")
    outside = Text("outside", font_size=16, color=DIM_TEXT).next_to(membrane, UP, buff=0.15)
    inside = Text("inside", font_size=16, color=DIM_TEXT).next_to(membrane, DOWN, buff=0.15)
    panel = VGroup(membrane, na, k, outside, inside)
    if panel_label:
        panel.add(Text(panel_label, font_size=22, color=TEXT_COLOR).next_to(panel, UP, buff=0.2))
    return panel


def make_state_panel(title: str, voltage: str, color: str, arrow_kind: str) -> VGroup:
    panel = RoundedRectangle(width=3.2, height=2.65, corner_radius=0.16, color=color, fill_color="#0D1A2A", fill_opacity=0.7, stroke_width=2.0)
    ttl = Text(title, font_size=22, color=color, weight="BOLD").next_to(panel.get_top(), DOWN, buff=0.20)
    mem = create_membrane_patch(width=2.35, lipid_count=11).move_to(panel.get_center() + DOWN * 0.02)
    volt = Text(voltage, font_size=19, color=TEXT_COLOR).next_to(mem, DOWN, buff=0.20)
    if arrow_kind == "in":
        arr = current_arrow(panel.get_center() + UP * 0.54, panel.get_center() + DOWN * 0.08, NA_COLOR, "Na+ in").scale(0.86)
    elif arrow_kind == "out":
        arr = current_arrow(panel.get_center() + DOWN * 0.08, panel.get_center() + UP * 0.54, K_COLOR, "K+ out").scale(0.86)
    else:
        arr = VGroup(Text("balanced leaks", font_size=16, color=DIM_TEXT).move_to(panel.get_center() + UP * 0.55))
    return VGroup(panel, ttl, mem, volt, arr)


# -----------------------------------------------------------------------------
# Scene section functions
# -----------------------------------------------------------------------------

def play_opening_neuron(scene: MovingCameraScene, clear: bool = False) -> None:
    # Approx. duration: 30-45 s.
    # Voice-over:
    # "A neuron receives many small synaptic signals. Somehow those graded inputs
    # are converted into brief, stereotyped action potentials that travel down an
    # axon. The question is how that conversion happens."
    reset_camera(scene)
    title = section_title(
        "Action potentials and postsynaptic potentials",
        "How small synaptic voltages become a spike"
    )
    neuron = create_stylized_neuron(scale=0.98, center=LEFT * 3.15 + DOWN * 0.20, with_labels=True)
    axes_group = make_voltage_axes(width=4.75, height=2.35, y_range=(-90, 45, 30))
    place_in_box(axes_group, RIGHT * 3.10 + DOWN * 0.18, 5.35, 2.75)
    axes = axes_group.axes
    rest_line = horizontal_voltage_line(axes, -70, REST_COLOR, "-70 mV", dashed=False)
    trace = plot_psps(axes, [(0.10, 2.5), (0.23, 3.0), (0.42, 2.0), (0.58, 3.5)], color=EPSP_COLOR, stroke_width=3.5)
    graph_backing = SurroundingRectangle(axes_group, buff=0.18, color=DIM_TEXT, fill_color="#07101C", fill_opacity=0.24, stroke_width=1.1, corner_radius=0.12)

    question = Text(
        "How does a neuron convert many small inputs\ninto a digital-like spike?",
        font_size=28,
        color=TEXT_COLOR,
        line_spacing=0.9,
    )
    fit_to_box(question, 6.6, 0.78)
    question_card = make_content_card(question, padding=0.16, stroke_color=AP_COLOR, fill_opacity=0.28)
    place_in_box(question_card, UP * 2.02, 7.0, 1.0)
    move_below_title(question_card, title, buff=0.22)
    avoid_branding_area(question_card)
    cap = caption(
        "A neuron receives many small synaptic inputs on its dendrites. The soma and axon hillock decide whether those inputs become a spike.",
        accent_color=EPSP_COLOR,
    )
    layout_two_column(neuron, VGroup(graph_backing, axes_group), left_center=LEFT * 3.10 + DOWN * 0.25, right_center=RIGHT * 3.10 + DOWN * 0.20, left_width=5.85, right_width=5.35, max_height=3.50)
    move_above_caption(VGroup(graph_backing, axes_group), cap, buff=0.22)
    move_below_title(VGroup(neuron, graph_backing, axes_group), title, buff=0.36)
    keep_inside_frame(neuron)

    scene.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(cap), run_time=ert(0.65))
    scene.play(Create(neuron.dendrites), FadeIn(neuron.soma), FadeIn(neuron.hillock), Create(neuron.axon), Create(neuron.terminals), run_time=ert(1.10))
    scene.play(FadeIn(neuron.labels, lag_ratio=0.15), run_time=ert(0.45))

    paths = [
        CubicBezier(LEFT * 5.85 + UP * 1.45, LEFT * 5.15 + UP * 1.25, LEFT * 4.60 + UP * 0.95, LEFT * 3.85 + UP * 0.62),
        CubicBezier(LEFT * 5.75 + UP * 0.40, LEFT * 5.10 + UP * 0.32, LEFT * 4.55 + UP * 0.18, LEFT * 3.75 + UP * 0.05),
        CubicBezier(LEFT * 5.65 + DOWN * 1.25, LEFT * 5.00 + DOWN * 1.05, LEFT * 4.45 + DOWN * 0.80, LEFT * 3.75 + DOWN * 0.62),
        CubicBezier(LEFT * 4.20 + UP * 2.20, LEFT * 3.90 + UP * 1.82, LEFT * 3.65 + UP * 1.35, LEFT * 3.42 + UP * 0.88),
    ]
    dots = VGroup(*[Dot(path.get_start(), radius=0.07, color=EPSP_COLOR) for path in paths])
    flashes = [ShowPassingFlash(path.copy().set_stroke(EPSP_COLOR, width=6, opacity=0.8), time_width=0.45) for path in paths]
    scene.add(dots)
    scene.play(
        LaggedStart(*[MoveAlongPath(dot, path) for dot, path in zip(dots, paths)], lag_ratio=0.18),
        LaggedStart(*flashes, lag_ratio=0.18),
        run_time=ert(1.15),
        rate_func=smooth,
    )
    cap = replace_caption(
        scene,
        cap,
        "Each incoming bump is graded: it can be small or large, and it fades with time and distance.",
        accent_color=EPSP_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.play(FadeOut(dots), run_time=ert(0.18))
    scene.play(FadeIn(graph_backing), FadeIn(axes_group), Create(rest_line), run_time=ert(0.55))
    scene.play(Create(trace), run_time=ert(0.85))
    cap = replace_caption(
        scene,
        cap,
        "Membrane voltage starts near -70 mV. The central question is how many analog-looking bumps can trigger a stereotyped spike.",
        accent_color=AP_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.play(FadeIn(question_card, shift=DOWN * 0.08), run_time=ert(0.60))
    scene.wait(ert(0.35))
    if clear:
        clear_scene(scene)


def play_neuron_input_output(scene: MovingCameraScene, clear: bool = False) -> None:
    # Approx. duration: 45-60 s.
    # Voice-over:
    # "At a coarse computational level, dendrites receive input, the soma and
    # axon hillock integrate, and the axon transmits output. This is not a
    # literal digital circuit: voltage is continuous. But once threshold is
    # reached, the action potential is effectively all-or-none."
    reset_camera(scene)
    title = section_title("Neuron as an input-output device")
    neuron = create_stylized_neuron(scale=1.03, center=LEFT * 2.82 + UP * 0.18, with_labels=False)

    input_label = Text("input", font_size=26, color=EPSP_COLOR).move_to(LEFT * 5.45 + UP * 1.68)
    integ_label = Text("integration", font_size=24, color=THRESHOLD_COLOR).next_to(neuron.soma, UP, buff=0.28)
    output_label = Text("output", font_size=26, color=AP_COLOR).move_to(RIGHT * 2.15 + UP * 1.28)
    arrows = VGroup(
        Arrow(input_label.get_right() + RIGHT * 0.08, neuron.dendrites.get_center() + LEFT * 0.85, color=EPSP_COLOR, buff=0.10, stroke_width=3),
        Arrow(integ_label.get_bottom(), neuron.hillock.get_center() + UP * 0.05, color=THRESHOLD_COLOR, buff=0.12, stroke_width=3),
        Arrow(neuron.axon.point_from_proportion(0.74), output_label.get_left() + LEFT * 0.08, color=AP_COLOR, buff=0.10, stroke_width=3),
    )

    axes_group = make_voltage_axes(width=4.85, height=1.78, y_range=(-90, 45, 30)).move_to(RIGHT * 2.82 + DOWN * 1.52)
    axes = axes_group.axes
    rest = horizontal_voltage_line(axes, -70, REST_COLOR, "rest", dashed=False)
    threshold = horizontal_voltage_line(axes, -55, THRESHOLD_COLOR, "threshold", dashed=True)

    def io_trace(t: float) -> float:
        graded = psp_voltage(t, [(0.08, 4.0), (0.19, 5.0), (0.30, 5.0), (0.43, 7.0)], rest=-70)
        if t > 0.57:
            # Attach a stereotyped spike after enough integration.
            return action_potential_voltage((t - 0.57) / 0.38) if t < 0.95 else -70
        return graded

    trace = make_trace_from_function(axes, io_trace, 0, 1, color=AP_COLOR, stroke_width=4)
    graph_backing = SurroundingRectangle(axes_group, buff=0.18, color=DIM_TEXT, fill_color="#07101C", fill_opacity=0.24, stroke_width=1.1, corner_radius=0.12)
    analog_text = Text("graded PSPs", font_size=18, color=EPSP_COLOR).next_to(axes_group, UP, buff=0.10).align_to(axes_group, LEFT)
    spike_text = Text("all-or-none event", font_size=18, color=AP_COLOR).next_to(axes_group, UP, buff=0.10).align_to(axes_group, RIGHT)
    cap = caption(
        "At a coarse scale, dendrites collect inputs, the soma and hillock integrate them, and the axon carries the output.",
        accent_color=THRESHOLD_COLOR,
    )
    upper_group = VGroup(neuron, input_label, integ_label, output_label, arrows)
    graph_group = VGroup(graph_backing, axes_group, analog_text, spike_text)
    reserve_title_caption_space(upper_group, title, cap)
    move_above_caption(graph_group, cap, buff=0.24)
    avoid_branding_area(VGroup(output_label, arrows[2]))

    scene.play(FadeIn(title, shift=DOWN * 0.2), Create(neuron), FadeIn(cap), run_time=ert(0.90))
    scene.play(FadeIn(input_label), FadeIn(integ_label), FadeIn(output_label), GrowArrow(arrows[0]), GrowArrow(arrows[1]), GrowArrow(arrows[2]), run_time=ert(0.70))

    incoming_paths = [
        Line(LEFT * 5.55 + UP * 1.12, LEFT * 3.82 + UP * 0.72),
        Line(LEFT * 5.45 + UP * 0.34, LEFT * 3.74 + UP * 0.22),
        Line(LEFT * 5.25 + DOWN * 0.92, LEFT * 3.70 + DOWN * 0.48),
        Line(LEFT * 3.95 + UP * 2.08, LEFT * 3.35 + UP * 1.18),
        Line(LEFT * 3.58 + DOWN * 1.74, LEFT * 3.12 + DOWN * 1.05),
    ]
    input_dots = VGroup(*[Dot(p.get_start(), color=EPSP_COLOR, radius=0.06) for p in incoming_paths])
    scene.add(input_dots)
    scene.play(
        LaggedStart(*[MoveAlongPath(dot, path) for dot, path in zip(input_dots, incoming_paths)], lag_ratio=0.08),
        run_time=ert(0.90),
    )
    cap = replace_caption(
        scene,
        cap,
        "Individual synaptic inputs are usually weak. The important computation is their combined effect at the trigger zone.",
        accent_color=EPSP_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.play(FadeOut(input_dots), run_time=ert(0.16))
    scene.play(FadeIn(graph_backing), FadeIn(axes_group), Create(rest), Create(threshold), FadeIn(analog_text), run_time=ert(0.60))
    scene.play(Create(trace), FadeIn(spike_text), run_time=ert(1.05))
    scene.play(ShowPassingFlash(neuron.axon.copy().set_stroke(AP_COLOR, width=8), time_width=0.25), run_time=ert(0.45))
    cap = replace_caption(
        scene,
        cap,
        "The neuron is not literally digital: voltage is continuous. But once threshold is reached, the action potential is all-or-none.",
        accent_color=AP_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.wait(ert(0.35))
    if clear:
        clear_scene(scene)


def play_membrane_ion_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    # Approx. duration: 60-75 s.
    # Voice-over:
    # "The membrane is a barrier for charged particles. Ions such as sodium and
    # potassium have different concentrations inside and outside the neuron.
    # Channels make the barrier selectively permeable, so opening a channel is an
    # electrical event."
    reset_camera(scene)
    title = section_title("Cell membrane and ions", "Selective channels turn chemistry into voltage")
    membrane = create_membrane_patch(width=7.45, lipid_count=30).move_to(LEFT * 1.12 + DOWN * 0.05)
    outside = Text("outside", font_size=22, color=DIM_TEXT).move_to(LEFT * 5.45 + UP * 1.76)
    inside = Text("inside", font_size=22, color=DIM_TEXT).move_to(LEFT * 5.45 + DOWN * 1.62)

    na_out = random_ions("Na+", NA_COLOR, 12, (-4.70, 1.65), (0.88, 2.08), seed=2, radius=0.10)
    na_in = random_ions("Na+", NA_COLOR, 2, (-4.55, 1.55), (-2.08, -0.92), seed=3, radius=0.10)
    k_in = random_ions("K+", K_COLOR, 11, (-4.65, 1.65), (-2.08, -0.92), seed=4, radius=0.10)
    k_out = random_ions("K+", K_COLOR, 2, (-4.55, 1.55), (0.88, 2.08), seed=5, radius=0.10)

    closed_channel = draw_ion_channel(LEFT * 2.30 + DOWN * 0.05, color=NA_COLOR, label="closed", state="closed").scale(1.02)
    open_channel = draw_ion_channel(RIGHT * 0.15 + DOWN * 0.05, color=K_COLOR, label="open", state="open").scale(1.02)

    bars = VGroup(
        mini_bar("Na+", NA_COLOR, outside=1.2, inside=0.28),
        mini_bar("K+", K_COLOR, outside=0.35, inside=1.15),
    ).arrange(RIGHT, buff=0.44).scale(0.82)
    bar_title = Text("concentration intuition", font_size=18, color=TEXT_COLOR)
    bar_content = VGroup(bar_title, bars).arrange(DOWN, buff=0.14)
    bar_card = make_content_card(bar_content, padding=0.18, stroke_color=DIM_TEXT, fill_opacity=0.28)
    place_in_box(bar_card, RIGHT * 4.65 + UP * 0.80, 3.2, 2.65)

    blocked = VGroup(
        ion_particle("Na+", NA_COLOR, radius=0.10).move_to(LEFT * 2.95 + UP * 0.78),
        Arrow(LEFT * 2.95 + UP * 0.54, LEFT * 2.95 + UP * 0.20, color=NA_COLOR, buff=0.05, stroke_width=3),
    )
    blocked_label = Text("blocked without channel", font_size=16, color=NA_COLOR)
    blocked_label_card = make_content_card(blocked_label, padding=0.10, stroke_color=NA_COLOR, fill_opacity=0.18).move_to(LEFT * 3.95 + UP * 0.86)
    pass_arrow = VGroup(Arrow(RIGHT * 0.15 + UP * 0.62, RIGHT * 0.15 + DOWN * 0.60, color=K_COLOR, buff=0.04, stroke_width=3.5, max_tip_length_to_length_ratio=0.18))
    pass_label = Text("K+ through channel", font_size=16, color=K_COLOR)
    pass_label_card = make_content_card(pass_label, padding=0.10, stroke_color=K_COLOR, fill_opacity=0.18).move_to(RIGHT * 1.60 + UP * 0.84)
    cap = caption(
        "The cell membrane is a lipid barrier. Charged ions do not cross freely unless a channel is open.",
        accent_color=MEMBRANE,
    )
    core_group = VGroup(membrane, outside, inside, na_out, na_in, k_in, k_out, closed_channel, open_channel, blocked, blocked_label_card, pass_arrow, pass_label_card)
    reserve_title_caption_space(core_group, title, cap)
    avoid_branding_area(bar_card)

    scene.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(cap), run_time=ert(0.55))
    scene.play(FadeIn(membrane), FadeIn(outside), FadeIn(inside), run_time=ert(0.60))
    scene.play(FadeIn(na_out, lag_ratio=0.02), FadeIn(na_in), FadeIn(k_in, lag_ratio=0.02), FadeIn(k_out), run_time=ert(0.75))
    cap = replace_caption(
        scene,
        cap,
        "Na+ is high outside and low inside. K+ is high inside and low outside. These gradients store electrochemical energy.",
        accent_color=NA_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.play(FadeIn(closed_channel), FadeIn(open_channel), run_time=ert(0.52))
    scene.play(FadeIn(blocked), FadeIn(blocked_label_card), run_time=ert(0.42))
    scene.play(Indicate(closed_channel, color=NA_COLOR), run_time=ert(0.45))
    cap = replace_caption(
        scene,
        cap,
        "A closed channel preserves the barrier. An open selective channel lets one ion species move down its electrochemical drive.",
        accent_color=K_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.play(GrowArrow(pass_arrow[0]), FadeIn(pass_label_card), run_time=ert(0.48))
    scene.play(FadeIn(bar_card), run_time=ert(0.55))
    cap = replace_caption(
        scene,
        cap,
        "Voltage changes because selective permeability turns ionic gradients into electrical current.",
        accent_color=AP_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.wait(ert(0.35))
    if clear:
        clear_scene(scene)


def play_resting_potential_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    # Approx. duration: 60-75 s.
    # Voice-over:
    # "At rest, the inside of the neuron is negative relative to the outside.
    # This emerges from ionic gradients and selective permeability, especially
    # potassium leak permeability. Pumps do not create a spike directly; they
    # maintain the gradients that make signaling possible."
    reset_camera(scene)
    title = section_title("Resting membrane potential", "A dynamic balance near -70 mV")

    membrane = create_membrane_patch(width=5.75, lipid_count=24).move_to(LEFT * 3.02 + UP * 0.08)
    k_leak = draw_ion_channel(LEFT * 3.68 + UP * 0.08, color=K_COLOR, label=None, state="open").scale(0.88)
    k_leak_label = Text("K+ leak", font_size=15, color=K_COLOR).next_to(k_leak, DOWN, buff=0.12)
    na_leak = draw_ion_channel(LEFT * 2.36 + UP * 0.08, color=NA_COLOR, label=None, state="open").scale(0.78)
    na_leak_label = Text("small Na+ leak", font_size=15, color=NA_COLOR).next_to(na_leak, DOWN, buff=0.12)
    pump = RoundedRectangle(width=0.62, height=0.76, corner_radius=0.14, color=PUMP_COLOR, fill_color=PUMP_COLOR, fill_opacity=0.18, stroke_width=2.2).move_to(LEFT * 4.85 + UP * 0.08)
    pump_lab = Text("Na/K\npump", font_size=16, color=PUMP_COLOR, line_spacing=0.75).move_to(pump)
    pump_group = VGroup(pump, pump_lab)

    k_ions = VGroup(*[ion_particle("K+", K_COLOR, radius=0.095, text_color=WHITE).move_to(LEFT * 3.85 + DOWN * (0.75 + 0.22 * i) + RIGHT * (0.12 * ((i % 2) - 0.5))) for i in range(4)])
    neg_inside = VGroup(*[Text("-", font_size=22, color=IPSP_COLOR).move_to(LEFT * (1.85 + 0.36 * i) + DOWN * 1.40) for i in range(8)])

    axes_group = make_voltage_axes(width=4.80, height=2.34, y_range=(-90, 20, 20)).move_to(RIGHT * 3.35 + UP * 0.72)
    axes = axes_group.axes
    rest_line = horizontal_voltage_line(axes, -70, REST_COLOR, None, dashed=False)
    rest_label = make_content_card(
        Text("rest: about -70 mV", font_size=14, color=REST_COLOR),
        padding=0.06,
        stroke_color=REST_COLOR,
        fill_opacity=0.30,
    )
    rest_label.move_to(axes.c2p(0.70, -50.0))
    rest_label.set_z_index(4)
    trace = make_trace_from_function(axes, lambda t: -70 + 1.0 * np.sin(10 * t) * np.exp(-1.5 * t), 0, 1, color=REST_COLOR, stroke_width=4)

    nernst = VGroup(
        Text("Nernst intuition", font_size=20, color=TEXT_COLOR),
        Text("E_X ~ log([X]_out / [X]_in)", font_size=24, color=TEXT_COLOR),
        Text("Gradients bias voltage; permeability decides impact.", font_size=16, color=DIM_TEXT),
    ).arrange(DOWN, buff=0.12)
    fit_to_box(nernst, 4.55, 0.95)
    nernst_card = make_content_card(nernst, padding=0.16, stroke_color=THRESHOLD_COLOR, fill_opacity=0.22)
    place_in_box(nernst_card, RIGHT * 3.45 + DOWN * 1.68, 4.75, 1.20)
    graph_backing = SurroundingRectangle(axes_group, buff=0.18, color=DIM_TEXT, fill_color="#07101C", fill_opacity=0.24, stroke_width=1.1, corner_radius=0.12)

    k_arrow = VGroup(Arrow(LEFT * 3.96 + DOWN * 0.48, LEFT * 3.96 + UP * 0.60, color=K_COLOR, buff=0.04, stroke_width=3.2, max_tip_length_to_length_ratio=0.18))
    k_arrow_label = make_content_card(Text("K+ tends outward", font_size=15, color=K_COLOR), padding=0.08, stroke_color=K_COLOR, fill_opacity=0.16).move_to(LEFT * 5.15 + UP * 0.75)
    na_arrow = VGroup(Arrow(LEFT * 2.05 + UP * 0.56, LEFT * 2.05 + DOWN * 0.28, color=NA_COLOR, buff=0.04, stroke_width=3.2, max_tip_length_to_length_ratio=0.18))
    na_arrow_label = make_content_card(Text("small Na+ inward", font_size=15, color=NA_COLOR), padding=0.08, stroke_color=NA_COLOR, fill_opacity=0.16).move_to(LEFT * 1.20 + UP * 0.78)
    pump_arrows = VGroup(
        Arrow(LEFT * 4.88 + DOWN * 0.38, LEFT * 4.88 + UP * 0.50, color=NA_COLOR, buff=0.05, stroke_width=3),
        Arrow(LEFT * 4.66 + UP * 0.50, LEFT * 4.66 + DOWN * 0.38, color=K_COLOR, buff=0.05, stroke_width=3),
    )
    cap = caption(
        "At rest, the inside of the neuron is negative relative to outside, often around -70 mV.",
        accent_color=REST_COLOR,
    )
    left_panel = VGroup(membrane, k_leak, k_leak_label, na_leak, na_leak_label, pump_group, k_ions, neg_inside, k_arrow, k_arrow_label, na_arrow, na_arrow_label, pump_arrows)
    right_panel = VGroup(graph_backing, axes_group, rest_label, nernst_card)
    layout_two_column(left_panel, right_panel, left_center=LEFT * 3.22 + DOWN * 0.08, right_center=RIGHT * 3.22 + DOWN * 0.20, left_width=6.20, right_width=5.35, max_height=4.10)
    reserve_title_caption_space(VGroup(left_panel, right_panel), title, cap)

    scene.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(cap), run_time=ert(0.55))
    scene.play(FadeIn(membrane), FadeIn(k_leak), FadeIn(k_leak_label), FadeIn(na_leak), FadeIn(na_leak_label), FadeIn(pump_group), FadeIn(neg_inside), run_time=ert(0.75))
    scene.play(FadeIn(k_ions), run_time=ert(0.35))
    scene.play(GrowArrow(k_arrow[0]), FadeIn(k_arrow_label), run_time=ert(0.42))
    cap = replace_caption(
        scene,
        cap,
        "Because K+ permeability is relatively high, K+ leak strongly pulls the membrane voltage toward a negative value.",
        accent_color=K_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.play(GrowArrow(na_arrow[0]), FadeIn(na_arrow_label), run_time=ert(0.42))
    scene.play(GrowArrow(pump_arrows[0]), GrowArrow(pump_arrows[1]), run_time=ert(0.42))
    cap = replace_caption(
        scene,
        cap,
        "The Na+/K+ pump does not create the spike directly. It maintains the ion gradients that make excitability possible.",
        accent_color=PUMP_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.play(FadeIn(graph_backing), FadeIn(axes_group), Create(rest_line), FadeIn(rest_label), Create(trace), run_time=ert(0.80))
    scene.play(FadeIn(nernst_card, shift=UP * 0.1), run_time=ert(0.55))
    cap = replace_caption(
        scene,
        cap,
        "Nernst intuition: concentration ratios bias each ion's preferred voltage; permeability decides how much that ion matters.",
        accent_color=THRESHOLD_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.wait(ert(0.30))
    if clear:
        clear_scene(scene)


def play_depolarization_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    # Approx. duration: 45-60 s.
    # Voice-over:
    # "Depolarization means the membrane potential becomes less negative.
    # Hyperpolarization means it becomes more negative. These terms describe
    # movement relative to the resting potential, not whether the cell is
    # absolutely positive or negative."
    reset_camera(scene)
    title = section_title("Depolarization and hyperpolarization")
    panels = VGroup(
        make_state_panel("hyperpolarized", "V_m below rest", IPSP_COLOR, "out"),
        make_state_panel("resting", "about -70 mV", REST_COLOR, "balanced"),
        make_state_panel("depolarized", "V_m less negative", EPSP_COLOR, "in"),
    )
    arrange_cleanly(panels, RIGHT, buff=0.42, max_width=10.55, max_height=2.12)
    panels.move_to(UP * 0.78)

    axes_group = make_voltage_axes(width=6.70, height=1.25, y_range=(-90, -40, 10)).move_to(DOWN * 1.78)
    axes = axes_group.axes
    rest = horizontal_voltage_line(axes, -70, REST_COLOR, "rest", dashed=False)
    trace = make_trace_from_function(
        axes,
        lambda t: -70 - 11 * np.exp(-((t - 0.18) / 0.09) ** 2) + 15 * np.exp(-((t - 0.74) / 0.10) ** 2),
        0,
        1,
        color=AP_COLOR,
        stroke_width=4,
    )
    graph_backing = SurroundingRectangle(axes_group, buff=0.16, color=DIM_TEXT, fill_color="#07101C", fill_opacity=0.24, stroke_width=1.1, corner_radius=0.12)
    defs = VGroup(
        Text("depolarization: V_m becomes less negative", font_size=19, color=EPSP_COLOR),
        Text("hyperpolarization: V_m becomes more negative", font_size=19, color=IPSP_COLOR),
    ).arrange(DOWN, buff=0.06)
    defs_card = make_content_card(defs, padding=0.14, stroke_color=THRESHOLD_COLOR, fill_opacity=0.22)
    place_in_box(defs_card, UP * 2.18, 7.8, 0.72)
    cap = caption(
        "Depolarization and hyperpolarization describe movement relative to rest, not whether the cell is absolutely positive.",
        accent_color=THRESHOLD_COLOR,
    )
    move_below_title(defs_card, title, buff=0.18)
    move_below_title(panels, defs_card, buff=0.20)
    move_above_caption(VGroup(graph_backing, axes_group), cap, buff=0.24)

    scene.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(cap), run_time=ert(0.55))
    scene.play(FadeIn(defs_card, shift=DOWN * 0.08), run_time=ert(0.45))
    scene.play(LaggedStart(*[FadeIn(p, shift=UP * 0.10) for p in panels], lag_ratio=0.14), run_time=ert(0.85))
    scene.play(FadeIn(graph_backing), FadeIn(axes_group), Create(rest), run_time=ert(0.50))
    scene.play(Create(trace), run_time=ert(0.90))
    cap = replace_caption(
        scene,
        cap,
        "Na+ entry tends to depolarize. K+ exit or inhibitory synaptic current tends to hyperpolarize or oppose depolarization.",
        accent_color=EPSP_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.play(Indicate(panels[0], color=IPSP_COLOR), Indicate(panels[2], color=EPSP_COLOR), run_time=ert(0.45))
    scene.wait(ert(0.30))
    if clear:
        clear_scene(scene)


def play_postsynaptic_potential_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    # Approx. duration: 75-90 s.
    # Voice-over:
    # "A postsynaptic potential is a local, graded voltage change caused by
    # synaptic input. EPSPs push voltage upward toward threshold. IPSPs pull it
    # downward or shunt current. Spikes usually require many postsynaptic
    # potentials summing in time and across dendrites."
    reset_camera(scene)
    title = section_title("Postsynaptic potentials", "Local graded signals: EPSPs and IPSPs")

    cap = caption(
        "A postsynaptic potential is a local graded voltage change caused by synaptic input.",
        accent_color=EPSP_COLOR,
    )

    # Stage A: what a PSP is, with one clean EPSP graph.
    syn = make_synapse(LEFT * 3.95 + UP * 0.68, scale=1.12)
    dend = Line(LEFT * 5.50 + DOWN * 0.18, LEFT * 2.50 + DOWN * 0.18, color=DENDRITE_COLOR, stroke_width=8, stroke_opacity=0.8)
    nt = VGroup(*[
        Circle(radius=0.05, color=EPSP_COLOR, fill_color=EPSP_COLOR, fill_opacity=0.9).move_to(
            syn.terminal.get_center() + DOWN * 0.1 + RIGHT * (0.1 * i - 0.1)
        )
        for i in range(3)
    ])
    epsp_axes_group = make_voltage_axes(width=4.55, height=2.28, y_range=(-82, -48, 10)).move_to(RIGHT * 2.85 + DOWN * 0.20)
    epsp_axes = epsp_axes_group.axes
    epsp_rest = horizontal_voltage_line(epsp_axes, -70, REST_COLOR, None, dashed=False)
    epsp_trace = plot_psps(epsp_axes, [(0.14, 9.0)], color=EPSP_COLOR, stroke_width=4)
    epsp_lab = Text("EPSP", font_size=25, color=EPSP_COLOR).next_to(epsp_axes_group, UP, buff=0.12)
    epsp_backing = SurroundingRectangle(VGroup(epsp_axes_group, epsp_lab), buff=0.18, color=EPSP_COLOR, fill_color="#07101C", fill_opacity=0.22, stroke_width=1.1, corner_radius=0.12)
    stage_a = VGroup(syn, dend, nt, epsp_backing, epsp_axes_group, epsp_lab, epsp_rest, epsp_trace)
    layout_two_column(VGroup(syn, dend, nt), VGroup(epsp_backing, epsp_axes_group, epsp_lab), left_center=LEFT * 3.85 + UP * 0.18, right_center=RIGHT * 2.85 + DOWN * 0.10, left_width=4.8, right_width=5.3, max_height=3.2)
    reserve_title_caption_space(stage_a, title, cap)

    scene.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(cap), run_time=ert(0.55))
    scene.play(FadeIn(dend), FadeIn(syn), run_time=ert(0.70))
    scene.play(LaggedStart(*[mob.animate.shift(DOWN * 0.46) for mob in nt], lag_ratio=0.10), run_time=ert(0.45))
    scene.play(FadeIn(epsp_backing), FadeIn(epsp_axes_group), Create(epsp_rest), FadeIn(epsp_lab), run_time=ert(0.50))
    scene.play(Create(epsp_trace), run_time=ert(0.60))
    cap = replace_caption(
        scene,
        cap,
        "An EPSP is excitatory: it nudges V_m upward toward threshold, but one EPSP usually is not enough to spike.",
        accent_color=EPSP_COLOR,
        run_time=0.28,
        time_fn=ert,
    )

    # Stage B: clean EPSP/IPSP comparison cards.
    epsp_comp_axes_group = make_voltage_axes(width=4.25, height=2.15, y_range=(-82, -48, 10)).move_to(LEFT * 2.72 + DOWN * 0.05)
    epsp_comp_axes = epsp_comp_axes_group.axes
    epsp_comp_rest = horizontal_voltage_line(epsp_comp_axes, -70, REST_COLOR, None, dashed=False)
    epsp_comp_trace = plot_psps(epsp_comp_axes, [(0.14, 9.0)], color=EPSP_COLOR, stroke_width=4)
    epsp_comp_lab = Text("EPSP", font_size=25, color=EPSP_COLOR).next_to(epsp_comp_axes_group, UP, buff=0.14)
    epsp_comp_card = SurroundingRectangle(VGroup(epsp_comp_axes_group, epsp_comp_lab), buff=0.18, color=EPSP_COLOR, fill_color="#07101C", fill_opacity=0.22, stroke_width=1.1, corner_radius=0.12)

    ipsp_axes_group = make_voltage_axes(width=4.25, height=2.15, y_range=(-90, -48, 10)).move_to(RIGHT * 2.72 + DOWN * 0.05)
    ipsp_axes = ipsp_axes_group.axes
    ipsp_rest = horizontal_voltage_line(ipsp_axes, -70, REST_COLOR, None, dashed=False)
    ipsp_trace = plot_psps(ipsp_axes, [(0.14, -8.0)], color=IPSP_COLOR, stroke_width=4)
    ipsp_lab = Text("IPSP", font_size=25, color=IPSP_COLOR).next_to(ipsp_axes_group, UP, buff=0.14)
    ipsp_card = SurroundingRectangle(VGroup(ipsp_axes_group, ipsp_lab), buff=0.18, color=IPSP_COLOR, fill_color="#07101C", fill_opacity=0.22, stroke_width=1.1, corner_radius=0.12)
    comparison_group = VGroup(
        epsp_comp_card,
        epsp_comp_axes_group,
        epsp_comp_lab,
        epsp_comp_rest,
        epsp_comp_trace,
        ipsp_card,
        ipsp_axes_group,
        ipsp_lab,
        ipsp_rest,
        ipsp_trace,
    )
    layout_two_column(VGroup(epsp_comp_card, epsp_comp_axes_group, epsp_comp_lab), VGroup(ipsp_card, ipsp_axes_group, ipsp_lab), left_center=LEFT * 2.72, right_center=RIGHT * 2.72, left_width=4.8, right_width=4.8, max_height=3.05)
    reserve_title_caption_space(comparison_group, title, cap)

    scene.play(FadeOut(stage_a), run_time=ert(0.35))
    scene.play(
        FadeIn(epsp_comp_card),
        FadeIn(epsp_comp_axes_group),
        Create(epsp_comp_rest),
        FadeIn(epsp_comp_lab),
        FadeIn(ipsp_card),
        FadeIn(ipsp_axes_group),
        Create(ipsp_rest),
        FadeIn(ipsp_lab),
        run_time=ert(0.55),
    )
    scene.play(Create(epsp_comp_trace), Create(ipsp_trace), run_time=ert(0.70))
    cap = replace_caption(
        scene,
        cap,
        "An IPSP is inhibitory: it moves V_m downward or shunts current, making threshold harder to reach.",
        accent_color=IPSP_COLOR,
        run_time=0.28,
        time_fn=ert,
    )

    # Stage C: summation, with neuron and graph separated into two columns.
    summ_axes_group = make_voltage_axes(width=5.05, height=2.36, y_range=(-90, -40, 10)).move_to(RIGHT * 2.80 + UP * 0.10)
    summ_axes = summ_axes_group.axes
    summ_rest = horizontal_voltage_line(summ_axes, -70, REST_COLOR, "rest", dashed=False)
    summ_thresh = horizontal_voltage_line(summ_axes, -55, THRESHOLD_COLOR, "threshold", dashed=True)
    temp_events = [(0.06, 4.5), (0.13, 4.5), (0.20, 4.5), (0.27, 4.5), (0.34, 4.5), (0.41, 4.0)]
    temp_trace = plot_psps(summ_axes, temp_events, color=EPSP_COLOR, stroke_width=4)
    summ_lab = Text("temporal + spatial summation", font_size=23, color=TEXT_COLOR).next_to(summ_axes_group, UP, buff=0.12)
    many_note = Text("often ~20-50 EPSPs are needed", font_size=17, color=DIM_TEXT)
    many_note_card = make_content_card(many_note, padding=0.12, stroke_color=AP_COLOR, fill_opacity=0.18).next_to(summ_axes_group, DOWN, buff=0.15)
    summ_backing = SurroundingRectangle(VGroup(summ_axes_group, summ_lab, many_note_card), buff=0.18, color=DIM_TEXT, fill_color="#07101C", fill_opacity=0.20, stroke_width=1.1, corner_radius=0.12)

    mini_neuron = create_stylized_neuron(scale=0.62, center=LEFT * 3.55 + DOWN * 0.20, with_labels=False)
    input_sites = [LEFT * 4.78 + UP * 0.48, LEFT * 4.90 + DOWN * 0.12, LEFT * 4.68 + DOWN * 0.72, LEFT * 4.20 + UP * 0.95]
    site_dots = VGroup(*[Dot(p, radius=0.06, color=EPSP_COLOR) for p in input_sites])
    site_arrows = VGroup(*[
        Arrow(p, mini_neuron.soma.get_center() + LEFT * 0.12, color=EPSP_COLOR, buff=0.10, stroke_width=2.5, max_tip_length_to_length_ratio=0.12)
        for p in input_sites
    ])
    summation_group = VGroup(mini_neuron, site_dots, site_arrows, summ_backing, summ_axes_group, summ_lab, many_note_card)
    layout_two_column(VGroup(mini_neuron, site_dots, site_arrows), VGroup(summ_backing, summ_axes_group, summ_lab, many_note_card), left_center=LEFT * 3.55 + DOWN * 0.15, right_center=RIGHT * 2.80 + UP * 0.02, left_width=4.70, right_width=5.70, max_height=3.65)
    reserve_title_caption_space(summation_group, title, cap)

    scene.play(FadeOut(comparison_group), run_time=ert(0.35))
    scene.play(FadeIn(summ_backing), FadeIn(summ_axes_group), Create(summ_rest), Create(summ_thresh), FadeIn(summ_lab), run_time=ert(0.60))
    scene.play(Create(temp_trace), run_time=ert(0.85))
    cap = replace_caption(
        scene,
        cap,
        "Temporal summation: EPSPs close together in time can add before earlier bumps decay.",
        accent_color=THRESHOLD_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.play(FadeIn(mini_neuron), FadeIn(site_dots), LaggedStart(*[GrowArrow(a) for a in site_arrows], lag_ratio=0.1), FadeIn(many_note_card), run_time=ert(0.75))
    cap = replace_caption(
        scene,
        cap,
        "Spatial summation: inputs on different dendrites combine at the soma and hillock. Often about 20-50 EPSPs are needed.",
        accent_color=AP_COLOR,
        run_time=0.28,
        time_fn=ert,
    )
    scene.play(Indicate(summ_thresh, color=THRESHOLD_COLOR), run_time=ert(0.45))
    scene.wait(ert(0.35))
    if clear:
        clear_scene(scene)


def play_action_potential_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    # Approx. duration: 90-120 s.
    # Voice-over:
    # "The spike waveform has phases. Below threshold, inputs remain graded.
    # At threshold, voltage-gated sodium channels open, sodium flows in, and the
    # rising phase accelerates. Sodium channels then inactivate while potassium
    # channels open; potassium efflux repolarizes and can overshoot below rest.
    # The key threshold mechanism makes the spike all-or-none."
    reset_camera(scene)
    title = section_title("Action potential waveform", "Threshold opens a regenerative Na+ current")
    axes_group = make_voltage_axes(width=6.85, height=3.58, y_range=(-90, 45, 15)).to_edge(LEFT, buff=0.55).shift(DOWN * 0.22)
    axes = axes_group.axes
    rest = horizontal_voltage_line(axes, -70, REST_COLOR, "rest", dashed=False)
    thresh = horizontal_voltage_line(axes, -55, THRESHOLD_COLOR, "threshold", dashed=True)

    phase_intervals = [
        (0.00, 0.14, "resting", REST_COLOR),
        (0.14, 0.25, "threshold", THRESHOLD_COLOR),
        (0.25, 0.40, "Na+ influx", NA_COLOR),
        (0.40, 0.58, "K+ opens", K_COLOR),
        (0.58, 0.73, "afterhyperpolarization", IPSP_COLOR),
        (0.73, 1.00, "recovery", AP_COLOR),
    ]
    phase_segments = VGroup(*[
        plot_action_potential_waveform(axes, color=AP_COLOR, stroke_width=4.6, t_min=a, t_max=b)
        for a, b, _, _ in phase_intervals
    ])

    def place_channel_panel(panel_group: VGroup) -> VGroup:
        panel_group.scale(0.92)
        panel_group.to_edge(RIGHT, buff=0.64).shift(UP * 0.54)
        avoid_branding_area(panel_group)
        return panel_group

    panel = place_channel_panel(make_channel_panel("closed", "closed", "resting membrane"))
    phase_text = side_note("leak currents; voltage-gated Na+ closed", color=TEXT_COLOR).next_to(panel, DOWN, buff=0.35)

    mechanism = VGroup(
        Text("All-or-none threshold", font_size=26, color=THRESHOLD_COLOR, weight="BOLD"),
        Text("below threshold: graded response", font_size=20, color=DIM_TEXT),
        Text("at threshold: regenerative spike", font_size=20, color=AP_COLOR),
    ).arrange(DOWN, buff=0.10).scale(0.68).move_to(LEFT * 3.55 + UP * 2.36)

    dot = Dot(axes.c2p(0, -70), radius=0.07, color=AP_COLOR)
    glow = soft_glow(Circle(radius=0.07).move_to(dot), AP_COLOR, layers=3, max_width=11)
    marker = VGroup(glow, dot)
    cap = caption(
        "A spike is a stereotyped voltage waveform produced by voltage-gated Na+ and K+ channels.",
        accent_color=AP_COLOR,
    )
    move_above_caption(axes_group, cap, buff=0.22)
    move_below_title(mechanism, title, buff=0.16)
    move_above_caption(phase_text, cap, buff=0.20)

    scene.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(cap), run_time=rt(0.8))
    scene.play(FadeIn(axes_group), Create(rest), Create(thresh), FadeIn(panel), FadeIn(phase_text), FadeIn(marker), run_time=rt(1.5))
    scene.play(FadeIn(mechanism), run_time=rt(1.0))

    # Phase 1: resting.
    scene.play(Create(phase_segments[0]), marker.animate.move_to(axes.c2p(0.14, action_potential_voltage(0.14))), run_time=rt(1.1))
    cap = replace_caption(
        scene,
        cap,
        "Below threshold, membrane voltage can move gradually. The spike mechanism has not yet switched on.",
        accent_color=REST_COLOR,
    )

    # Phase 2: threshold reached.
    new_panel = place_channel_panel(make_channel_panel("closed", "closed", "threshold reached"))
    new_text = side_note("summed PSPs reach the trigger zone", color=THRESHOLD_COLOR).next_to(new_panel, DOWN, buff=0.35)
    scene.play(ReplacementTransform(panel, new_panel), ReplacementTransform(phase_text, new_text), Circumscribe(thresh, color=THRESHOLD_COLOR), run_time=rt(1.0))
    panel, phase_text = new_panel, new_text
    scene.play(Create(phase_segments[1]), marker.animate.move_to(axes.c2p(0.25, action_potential_voltage(0.25))), run_time=rt(1.1))
    cap = replace_caption(
        scene,
        cap,
        "At threshold, Na+ channel opening becomes regenerative: depolarization opens more Na+ channels.",
        accent_color=THRESHOLD_COLOR,
    )

    # Phase 3: rising phase, sodium influx.
    new_panel = place_channel_panel(make_channel_panel("open", "closed", "rising phase"))
    na_flux = current_arrow(new_panel.get_center() + LEFT * 0.75 + UP * 0.85, new_panel.get_center() + LEFT * 0.75 + DOWN * 0.65, NA_COLOR, "Na+ in")
    new_text = side_note("voltage-gated Na+ opens; depolarization accelerates", color=NA_COLOR).next_to(new_panel, DOWN, buff=0.35)
    scene.play(ReplacementTransform(panel, new_panel), ReplacementTransform(phase_text, new_text), run_time=rt(0.8))
    scene.play(GrowArrow(na_flux[0]), FadeIn(na_flux[1]), Create(phase_segments[2]), marker.animate.move_to(axes.c2p(0.40, action_potential_voltage(0.40))), run_time=rt(1.7))
    cap = replace_caption(
        scene,
        cap,
        "Rising phase: Na+ rushes inward, driving V_m rapidly upward.",
        accent_color=NA_COLOR,
    )
    scene.play(FadeOut(na_flux), run_time=rt(0.3))
    panel, phase_text = new_panel, new_text

    # Phase 4: Na+ inactivation and K+ opening.
    new_panel = place_channel_panel(make_channel_panel("inactive", "open", "repolarization"))
    k_flux = current_arrow(new_panel.get_center() + RIGHT * 0.75 + DOWN * 0.65, new_panel.get_center() + RIGHT * 0.75 + UP * 0.85, K_COLOR, "K+ out")
    new_text = side_note("Na+ inactivates; K+ efflux drives repolarization", color=K_COLOR).next_to(new_panel, DOWN, buff=0.35)
    scene.play(ReplacementTransform(panel, new_panel), ReplacementTransform(phase_text, new_text), run_time=rt(0.8))
    scene.play(GrowArrow(k_flux[0]), FadeIn(k_flux[1]), Create(phase_segments[3]), marker.animate.move_to(axes.c2p(0.58, action_potential_voltage(0.58))), run_time=rt(1.8))
    cap = replace_caption(
        scene,
        cap,
        "Falling phase: Na+ channels inactivate while K+ channels open, so K+ efflux repolarizes the membrane.",
        accent_color=K_COLOR,
    )
    panel, phase_text = new_panel, new_text

    # Phase 5: afterhyperpolarization.
    new_panel = place_channel_panel(make_channel_panel("closed", "open", "slow K+ closure"))
    new_text = side_note("K+ channels close slowly: voltage undershoots rest", color=IPSP_COLOR).next_to(new_panel, DOWN, buff=0.35)
    scene.play(ReplacementTransform(panel, new_panel), ReplacementTransform(phase_text, new_text), run_time=rt(0.8))
    scene.play(Create(phase_segments[4]), marker.animate.move_to(axes.c2p(0.73, action_potential_voltage(0.73))), run_time=rt(1.4))
    cap = replace_caption(
        scene,
        cap,
        "Afterhyperpolarization: K+ channels close slowly, so V_m briefly undershoots below rest.",
        accent_color=IPSP_COLOR,
    )
    panel, phase_text = new_panel, new_text

    # Phase 6: recovery.
    new_panel = place_channel_panel(make_channel_panel("closed", "closed", "recovery"))
    new_text = side_note("leak currents settle voltage; pumps maintain gradients", color=AP_COLOR).next_to(new_panel, DOWN, buff=0.35)
    scene.play(ReplacementTransform(panel, new_panel), ReplacementTransform(phase_text, new_text), FadeOut(k_flux), run_time=rt(0.8))
    scene.play(Create(phase_segments[5]), marker.animate.move_to(axes.c2p(1.0, -70)), run_time=rt(1.7))
    cap = replace_caption(
        scene,
        cap,
        "Recovery returns V_m near rest. Once threshold is reached, the spike is all-or-none rather than a bigger EPSP.",
        accent_color=AP_COLOR,
    )
    scene.play(Indicate(mechanism[0], color=THRESHOLD_COLOR), run_time=rt(0.9))
    scene.wait(rt(0.7))
    if clear:
        clear_scene(scene)


def play_refractory_propagation_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    # Approx. duration: 45-60 s.
    # Voice-over:
    # "An action potential regenerates locally along the axon. Current ahead of
    # the spike depolarizes the next patch of membrane. Behind the spike, sodium
    # channels are temporarily inactivated, which helps prevent immediate
    # backward propagation."
    reset_camera(scene)
    title = section_title("Refractory period and one-way propagation")
    axon_line = Line(LEFT * 5.5, RIGHT * 5.5, color=AXON_COLOR, stroke_width=6, stroke_opacity=0.75).shift(DOWN * 0.2)
    channels = VGroup()
    xs = np.linspace(-5.0, 5.0, 9)
    for x in xs:
        ch = draw_ion_channel(np.array([x, -0.2, 0]), height=0.55, width=0.25, color=NA_COLOR, state="closed")
        channels.add(ch)
    spike = make_spike_marker(AP_COLOR, radius=0.18).move_to([xs[0], -0.2, 0])
    wave_label = Text("moving spike", font_size=23, color=AP_COLOR).next_to(spike, UP, buff=0.35)
    forward_arrows = VGroup(*[Arrow([x - 0.35, 0.65, 0], [x + 0.35, 0.65, 0], color=AP_COLOR, stroke_width=3, buff=0.05) for x in xs[1:]])
    back_block = VGroup(
        Arrow(LEFT * 0.2 + DOWN * 1.3, LEFT * 1.1 + DOWN * 1.3, color=INACTIVE_COLOR, stroke_width=4, buff=0.05),
        Text("backward spike blocked", font_size=22, color=INACTIVE_COLOR).next_to(LEFT * 0.65 + DOWN * 1.3, DOWN, buff=0.12),
    )
    cap = caption(
        "An action potential regenerates along an unmyelinated axon by depolarizing the next patch of membrane.",
        accent_color=AP_COLOR,
    )

    scene.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(cap), run_time=rt(0.8))
    scene.play(Create(axon_line), FadeIn(channels), FadeIn(spike), FadeIn(wave_label), run_time=rt(1.4))
    for i in range(1, len(xs)):
        local_arrow = forward_arrows[i - 1]
        animations = [spike.animate.move_to([xs[i], -0.2, 0]), wave_label.animate.move_to([xs[i], 0.45, 0]), GrowArrow(local_arrow)]
        if i > 1:
            animations.append(channels[i - 2].animate.set_opacity(0.35).set_color(INACTIVE_COLOR))
        scene.play(*animations, run_time=rt(0.45))
    inactive_zone = SurroundingRectangle(VGroup(*channels[:6]), color=INACTIVE_COLOR, buff=0.15, corner_radius=0.15)
    cap = replace_caption(
        scene,
        cap,
        "Behind the wave, Na+ channels are temporarily unavailable. This refractory state helps prevent immediate backward firing.",
        accent_color=INACTIVE_COLOR,
    )
    scene.play(FadeIn(inactive_zone), FadeIn(back_block), run_time=rt(1.0))
    scene.wait(rt(0.8))
    if clear:
        clear_scene(scene)


def play_myelinated_propagation_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    # Approx. duration: 60-75 s.
    # Voice-over:
    # "Myelin insulates the axon. Voltage-gated channels cluster at nodes of
    # Ranvier, so the spike is regenerated node by node. This saltatory
    # conduction is faster and more energy efficient than regenerating the spike
    # continuously along every patch of membrane."
    reset_camera(scene)
    title = section_title("Myelinated propagation", "Saltatory conduction jumps node to node")

    unmy = Line(LEFT * 5.4 + UP * 1.6, RIGHT * 5.4 + UP * 1.6, color=AXON_COLOR, stroke_width=6, stroke_opacity=0.65)
    unmy_label = Text("unmyelinated: continuous propagation", font_size=25, color=TEXT_COLOR).next_to(unmy, UP, buff=0.25)
    unmy_spike = make_spike_marker(AP_COLOR, radius=0.15).move_to(unmy.get_start())
    unmy_path = Line(unmy.get_start(), unmy.get_end())

    my = draw_myelin_and_nodes(LEFT * 5.4 + DOWN * 1.4, RIGHT * 5.4 + DOWN * 1.4, node_count=7)
    my_label = Text("myelinated: saltatory conduction", font_size=25, color=TEXT_COLOR).next_to(my, UP, buff=0.35)
    my_spike = make_spike_marker(AP_COLOR, radius=0.17).move_to(my.nodes[0].get_center())

    node_label = Text("nodes = repeaters", font_size=21, color=NODE_COLOR).next_to(my.nodes[2], DOWN, buff=0.45)
    myelin_label = Text("myelin = insulation", font_size=21, color=MYELIN_COLOR).next_to(my.myelin[2], DOWN, buff=0.45)
    compare = VGroup(
        Text("continuous", font_size=22, color=DIM_TEXT),
        Text("jumping, faster, less membrane to recharge", font_size=22, color=AP_COLOR),
    ).arrange(DOWN, buff=0.18).to_edge(RIGHT, buff=0.8)
    cap = caption(
        "In unmyelinated axons, the spike must be regenerated continuously along the membrane.",
        accent_color=AP_COLOR,
    )

    scene.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(cap), run_time=rt(0.8))
    scene.play(Create(unmy), FadeIn(unmy_label), FadeIn(unmy_spike), run_time=rt(1.0))
    scene.play(MoveAlongPath(unmy_spike, unmy_path), ShowPassingFlash(unmy.copy().set_stroke(AP_COLOR, width=8), time_width=0.12), run_time=rt(2.6), rate_func=linear)
    cap = replace_caption(
        scene,
        cap,
        "Myelin acts as insulation, so voltage spreads farther with less leak between exposed nodes.",
        accent_color=MYELIN_COLOR,
    )
    scene.play(FadeIn(my), FadeIn(my_label), FadeIn(my_spike), run_time=rt(1.2))

    for i in range(1, len(my.nodes)):
        node = my.nodes[i]
        prev = my.nodes[i - 1]
        jump_arrow = Arrow(prev.get_center() + UP * 0.12, node.get_center() + UP * 0.12, color=AP_COLOR, stroke_width=3.5, buff=0.16, max_tip_length_to_length_ratio=0.08)
        scene.play(GrowArrow(jump_arrow), my_spike.animate.move_to(node.get_center()), Flash(node, color=AP_COLOR, flash_radius=0.45), run_time=rt(0.42))
    cap = replace_caption(
        scene,
        cap,
        "Saltatory conduction: nodes of Ranvier regenerate the spike, so the signal appears to jump node to node.",
        accent_color=NODE_COLOR,
    )
    scene.play(FadeIn(node_label), FadeIn(myelin_label), FadeIn(compare), run_time=rt(1.0))
    scene.wait(rt(0.8))
    if clear:
        clear_scene(scene)


def play_computational_bridge_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    # Approx. duration: 45-60 s.
    # Voice-over:
    # "Computational neuroscience keeps the causal structure but chooses a level
    # of abstraction. Integrate-and-fire models summarize input, leak,
    # threshold, spike, and reset. Hodgkin-Huxley type models retain explicit ion
    # channel variables and reproduce the biophysical waveform."
    reset_camera(scene)
    title = section_title("Computational neuroscience bridge", "From mechanism to model")

    # Input spike trains
    input_group = VGroup()
    for row in range(4):
        y = 1.48 - row * 0.38
        line = Line(LEFT * 5.75 + UP * y, LEFT * 4.55 + UP * y, color=DIM_TEXT, stroke_width=1.5)
        spikes = VGroup()
        for x in [-5.52 + 0.28 * ((row + j) % 4) + 0.26 * j for j in range(3)]:
            spikes.add(Line([x, y - 0.12, 0], [x, y + 0.18, 0], color=EPSP_COLOR, stroke_width=3))
        input_group.add(line, spikes)
    input_label = Text("input spikes", font_size=24, color=EPSP_COLOR).next_to(input_group, UP, buff=0.18)

    weighted = RoundedRectangle(width=1.85, height=1.06, corner_radius=0.15, color=EPSP_COLOR, fill_color=EPSP_COLOR, fill_opacity=0.10, stroke_width=2.5).move_to(LEFT * 2.72 + UP * 0.78)
    weighted_text = Text("weighted\nPSPs", font_size=23, color=EPSP_COLOR, line_spacing=0.8).move_to(weighted)
    integ = RoundedRectangle(width=2.05, height=1.16, corner_radius=0.15, color=THRESHOLD_COLOR, fill_color=THRESHOLD_COLOR, fill_opacity=0.12, stroke_width=2.5).move_to(LEFT * 0.42 + UP * 0.78)
    integ_text = Text("membrane\nintegration", font_size=22, color=THRESHOLD_COLOR, line_spacing=0.8).move_to(integ)
    threshold_box = RoundedRectangle(width=1.76, height=1.02, corner_radius=0.15, color=AP_COLOR, fill_color=AP_COLOR, fill_opacity=0.10, stroke_width=2.5).move_to(RIGHT * 1.84 + UP * 0.78)
    threshold_text = Text("threshold\n+ reset", font_size=22, color=AP_COLOR, line_spacing=0.8).move_to(threshold_box)
    output = VGroup(
        Line(RIGHT * 3.22 + UP * 0.78, RIGHT * 5.24 + UP * 0.78, color=DIM_TEXT, stroke_width=1.5),
        Line(RIGHT * 4.25 + UP * 0.52, RIGHT * 4.25 + UP * 1.12, color=AP_COLOR, stroke_width=4),
        Text("output spike", font_size=23, color=AP_COLOR).move_to(RIGHT * 4.42 + UP * 1.42),
    )
    arrows = VGroup(
        Arrow(LEFT * 4.42 + UP * 0.78, LEFT * 3.72 + UP * 0.78, color=TEXT_COLOR, buff=0.08),
        Arrow(LEFT * 1.72 + UP * 0.78, LEFT * 1.05 + UP * 0.78, color=TEXT_COLOR, buff=0.08),
        Arrow(RIGHT * 0.74 + UP * 0.78, RIGHT * 1.04 + UP * 0.78, color=TEXT_COLOR, buff=0.08),
        Arrow(RIGHT * 2.74 + UP * 0.78, RIGHT * 3.18 + UP * 0.78, color=TEXT_COLOR, buff=0.08),
    )

    eq = VGroup(
        Text("tau dV/dt = -(V - V_rest) + I(t)", font_size=23, color=TEXT_COLOR),
        Text("if V >= V_th: spike, reset", font_size=21, color=TEXT_COLOR),
    ).arrange(DOWN, buff=0.14).move_to(DOWN * 1.15 + LEFT * 2.18)
    eq_box = SurroundingRectangle(eq, color=DIM_TEXT, buff=0.25, corner_radius=0.15)

    model_cards = VGroup(
        VGroup(
            Text("Hodgkin-Huxley", font_size=22, color=NA_COLOR, weight="BOLD"),
            Text("ion-channel dynamics", font_size=17, color=TEXT_COLOR),
            Text("m, h, n", font_size=18, color=TEXT_COLOR),
        ).arrange(DOWN, buff=0.12),
        VGroup(
            Text("Integrate-and-fire", font_size=22, color=AP_COLOR, weight="BOLD"),
            Text("voltage, threshold, reset", font_size=17, color=TEXT_COLOR),
            Text("V -> V_reset", font_size=18, color=TEXT_COLOR),
        ).arrange(DOWN, buff=0.12),
    ).arrange(DOWN, buff=0.25).move_to(RIGHT * 3.32 + DOWN * 1.36)
    for card in model_cards:
        rect = SurroundingRectangle(card, color=DIM_TEXT, buff=0.18, corner_radius=0.15)
        card.add_to_back(rect)
    model_cards.arrange(DOWN, buff=0.36).move_to(RIGHT * 3.32 + DOWN * 1.36)

    cap = caption(
        "Computational neuroscience chooses a level of abstraction for the same biological signal chain.",
        accent_color=AP_COLOR,
    )
    move_below_title(VGroup(input_group, input_label, weighted, weighted_text, integ, integ_text, threshold_box, threshold_text, output), title, buff=0.18)
    move_above_caption(VGroup(eq, eq_box, model_cards), cap, buff=0.22)

    scene.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(cap), run_time=rt(0.8))
    scene.play(FadeIn(input_group), FadeIn(input_label), run_time=rt(1.0))
    scene.play(FadeIn(weighted), FadeIn(weighted_text), GrowArrow(arrows[0]), run_time=rt(0.8))
    scene.play(FadeIn(integ), FadeIn(integ_text), GrowArrow(arrows[1]), run_time=rt(0.8))
    scene.play(FadeIn(threshold_box), FadeIn(threshold_text), GrowArrow(arrows[2]), run_time=rt(0.8))
    scene.play(FadeIn(output), GrowArrow(arrows[3]), run_time=rt(0.8))
    cap = replace_caption(
        scene,
        cap,
        "Integrate-and-fire models keep voltage integration, threshold, spike emission, and reset.",
        accent_color=THRESHOLD_COLOR,
    )
    scene.play(FadeIn(eq), FadeIn(eq_box), run_time=rt(1.2))
    cap = replace_caption(
        scene,
        cap,
        "Hodgkin-Huxley style models keep more biophysical detail by modeling channel gates and ionic currents.",
        accent_color=NA_COLOR,
    )
    scene.play(FadeIn(model_cards, lag_ratio=0.12), run_time=rt(1.1))
    cap = replace_caption(
        scene,
        cap,
        "Biology gives the mechanism. Models give a language to simulate and test it.",
        accent_color=AP_COLOR,
    )
    scene.wait(rt(0.8))
    if clear:
        clear_scene(scene)


def play_closing_summary_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    # Approx. duration: 30-45 s.
    # Voice-over:
    # "The elementary signal chain is now visible: synaptic inputs create EPSPs
    # and IPSPs, these sum at the trigger zone, threshold initiates an action
    # potential, and propagation carries the signal to the next synapse."
    reset_camera(scene)
    title = section_title("Closing summary")
    labels = [
        ("synaptic\ninputs", EPSP_COLOR),
        ("EPSPs /\nIPSPs", TEXT_COLOR),
        ("summation", THRESHOLD_COLOR),
        ("threshold", THRESHOLD_COLOR),
        ("action\npotential", AP_COLOR),
        ("axonal\npropagation", AP_COLOR),
        ("synaptic\noutput", EPSP_COLOR),
    ]
    pipeline = VGroup()
    boxes = VGroup()
    for text, color in labels:
        box = RoundedRectangle(width=1.42, height=0.96, corner_radius=0.14, color=color, fill_color=color, fill_opacity=0.10, stroke_width=2.2)
        lab = Text(text, font_size=18, color=color, line_spacing=0.82).move_to(box)
        item = VGroup(box, lab)
        boxes.add(item)
    boxes.arrange(RIGHT, buff=0.22).move_to(UP * 0.70)
    arrows = VGroup()
    for i in range(len(boxes) - 1):
        arrows.add(Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), color=DIM_TEXT, buff=0.08, max_tip_length_to_length_ratio=0.25))
    pipeline.add(boxes, arrows)

    axes_group = make_voltage_axes(width=4.85, height=1.82, y_range=(-90, 45, 30)).move_to(DOWN * 1.36 + LEFT * 2.05)
    axes = axes_group.axes
    rest = horizontal_voltage_line(axes, -70, REST_COLOR, None, dashed=False)
    thresh = horizontal_voltage_line(axes, -55, THRESHOLD_COLOR, "threshold", dashed=True)

    def summary_trace(t: float) -> float:
        if t < 0.52:
            return psp_voltage(t, [(0.08, 4.0), (0.18, -3.0), (0.27, 5.0), (0.36, 6.0), (0.44, 7.0)], rest=-70)
        return action_potential_voltage((t - 0.52) / 0.43) if t < 0.95 else -70

    trace = make_trace_from_function(axes, summary_trace, 0, 1, color=AP_COLOR, stroke_width=4)
    neuron = create_stylized_neuron(scale=0.46, center=RIGHT * 3.72 + DOWN * 1.37, with_labels=False)
    final_title = Text(
        "From postsynaptic potentials to action potentials:\nthe elementary signal of neural communication.",
        font_size=31,
        color=TEXT_COLOR,
        line_spacing=0.9,
    ).move_to(UP * 0.35)
    fit_to_box(final_title, 10.8, 1.25)
    cap = caption(
        "The full neural signal chain connects synaptic input to axonal output.",
        accent_color=AP_COLOR,
    )
    move_above_caption(VGroup(axes_group, neuron), cap, buff=0.22)

    scene.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(cap), run_time=rt(0.7))
    scene.play(FadeIn(boxes, lag_ratio=0.1), run_time=rt(1.4))
    scene.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.08), run_time=rt(1.0))
    cap = replace_caption(
        scene,
        cap,
        "Inputs create EPSPs and IPSPs. These sum at the hillock; threshold triggers an action potential.",
        accent_color=THRESHOLD_COLOR,
    )
    scene.play(FadeIn(axes_group), Create(rest), Create(thresh), Create(trace), FadeIn(neuron), run_time=rt(1.8))
    scene.play(ShowPassingFlash(neuron.axon.copy().set_stroke(AP_COLOR, width=8), time_width=0.2), run_time=rt(0.8))
    cap = replace_caption(
        scene,
        cap,
        "The spike propagates along the axon and becomes synaptic output for the next neuron.",
        accent_color=EPSP_COLOR,
    )
    scene.play(
        FadeOut(title),
        FadeOut(pipeline),
        FadeOut(axes_group),
        FadeOut(rest),
        FadeOut(thresh),
        FadeOut(trace),
        FadeOut(neuron),
        FadeIn(final_title, shift=UP * 0.2),
        run_time=rt(1.0),
    )
    scene.wait(rt(1.2))
    if clear:
        clear_scene(scene)


def play_funding_acknowledgement_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    reset_camera(scene)
    background = Rectangle(
        width=config.frame_width,
        height=config.frame_height,
        stroke_width=0,
        fill_color=FINAL_BG,
        fill_opacity=1,
    ).move_to(ORIGIN)
    scene.add(background)

    nsf_logo = ImageMobject(NSF_LOGO_PATH)
    nsf_logo.scale_to_fit_width(1.95).to_edge(UP, buff=0.42)

    usc_logo = ImageMobject(USC_LOGO_PATH)
    usc_logo.scale_to_fit_width(7.30).to_edge(DOWN, buff=0.48)
    usc_backing = Rectangle(
        width=usc_logo.width + 0.58,
        height=usc_logo.height + 0.30,
        stroke_width=0,
        fill_color=WHITE,
        fill_opacity=0.96,
    ).move_to(usc_logo)
    usc_group = Group(usc_backing, usc_logo)

    acknowledgement = VGroup(*[
        Text(line, font_size=27, color=FINAL_TEXT_COLOR, font=PROFESSIONAL_FONT)
        for line in textwrap.wrap(ACKNOWLEDGEMENT_TEXT, width=62)
    ]).arrange(DOWN, buff=0.14)
    if acknowledgement.width > 10.6:
        acknowledgement.scale_to_fit_width(10.6)
    acknowledgement.move_to(UP * 0.12)

    credits = VGroup(
        Text("Credits", font_size=18, color=FINAL_MUTED_TEXT_COLOR, font=PROFESSIONAL_FONT),
        Text(CREDIT_LINE, font_size=23, color=FINAL_TEXT_COLOR, font=PROFESSIONAL_FONT),
    ).arrange(DOWN, buff=0.10)
    if credits.width > 9.8:
        credits.scale_to_fit_width(9.8)
    credits.move_to(DOWN * 1.22)

    scene.play(
        FadeIn(nsf_logo, shift=DOWN * 0.12),
        FadeIn(acknowledgement, shift=UP * 0.12),
        FadeIn(credits, shift=UP * 0.08),
        FadeIn(usc_group, shift=UP * 0.12),
        run_time=1.2,
    )
    scene.wait(ACKNOWLEDGEMENT_DURATION)
    if clear:
        clear_scene(scene)


# -----------------------------------------------------------------------------
# Modular scene classes requested in the prompt
# -----------------------------------------------------------------------------

class NeuroScene(MovingCameraScene):
    def setup(self):
        super().setup()
        self.camera.background_color = DARK_BG


class OpeningNeuronScene(NeuroScene):
    def construct(self):
        play_opening_neuron(self, clear=False)


class NeuronInputOutputScene(NeuroScene):
    def construct(self):
        play_neuron_input_output(self, clear=False)


class MembraneIonScene(NeuroScene):
    def construct(self):
        play_membrane_ion_scene(self, clear=False)


class RestingPotentialScene(NeuroScene):
    def construct(self):
        play_resting_potential_scene(self, clear=False)


class DepolarizationScene(NeuroScene):
    def construct(self):
        play_depolarization_scene(self, clear=False)


class PostsynapticPotentialScene(NeuroScene):
    def construct(self):
        play_postsynaptic_potential_scene(self, clear=False)


class ActionPotentialScene(NeuroScene):
    def construct(self):
        play_action_potential_scene(self, clear=False)


class RefractoryPropagationScene(NeuroScene):
    def construct(self):
        play_refractory_propagation_scene(self, clear=False)


class MyelinatedPropagationScene(NeuroScene):
    def construct(self):
        play_myelinated_propagation_scene(self, clear=False)


class ComputationalBridgeScene(NeuroScene):
    def construct(self):
        play_computational_bridge_scene(self, clear=False)


class ClosingSummaryScene(NeuroScene):
    def construct(self):
        play_closing_summary_scene(self, clear=False)


class FundingAcknowledgementScene(NeuroScene):
    def construct(self):
        play_funding_acknowledgement_scene(self, clear=False)


# Optional single-scene render of the full video.
# This class is intentionally additional; it preserves the requested modular
# scene classes while making it easy to render a single continuous MP4.
class FullActionPotentialVideo(NeuroScene):
    def construct(self):
        play_opening_neuron(self, clear=True)
        play_neuron_input_output(self, clear=True)
        play_membrane_ion_scene(self, clear=True)
        play_resting_potential_scene(self, clear=True)
        play_depolarization_scene(self, clear=True)
        play_postsynaptic_potential_scene(self, clear=True)
        play_action_potential_scene(self, clear=True)
        play_refractory_propagation_scene(self, clear=True)
        play_myelinated_propagation_scene(self, clear=True)
        play_computational_bridge_scene(self, clear=True)
        play_closing_summary_scene(self, clear=True)
        play_funding_acknowledgement_scene(self, clear=False)


SCENE_ORDER = [
    "OpeningNeuronScene",
    "NeuronInputOutputScene",
    "MembraneIonScene",
    "RestingPotentialScene",
    "DepolarizationScene",
    "PostsynapticPotentialScene",
    "ActionPotentialScene",
    "RefractoryPropagationScene",
    "MyelinatedPropagationScene",
    "ComputationalBridgeScene",
    "ClosingSummaryScene",
    "FundingAcknowledgementScene",
]
