"""
integrate_and_fire_video_captioned.py

Caption-first Manim Community Edition video for:
"Integrate-and-fire neurons."

Scientific basis:
    /Users/baharsert/Downloads/CSCE 790 - 2 - Integrate-and-fire neurons.pdf

The script mirrors the visual style of the existing action-potential video:
dark background, stable captions, a small LINA mark, and a final
acknowledgement/credits page.

Quick render examples:
    manim -pql integrate_and_fire_video_captioned.py FullIntegrateAndFireVideo
    manim -pqh integrate_and_fire_video_captioned.py FullIntegrateAndFireVideo

Render one scene:
    manim -pql integrate_and_fire_video_captioned.py PulseIntegrationScene
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from manim import *


# -----------------------------------------------------------------------------
# Global style
# -----------------------------------------------------------------------------

DARK_BG = "#08111F"
TEXT_COLOR = "#EAF2FF"
DIM_TEXT = "#9AA8BF"
FINAL_BG = "#E6E8EB"
FINAL_TEXT_COLOR = "#18212D"
FINAL_MUTED_TEXT_COLOR = "#5A6573"
PROFESSIONAL_FONT = "Arial"

MEMBRANE = "#5F6F8A"
MEMBRANE_FILL = "#24314A"
CURRENT_COLOR = "#41E6B3"
VOLTAGE_COLOR = "#25D7FF"
THRESHOLD_COLOR = "#FFB000"
RESET_COLOR = "#FF6B6B"
LEAK_COLOR = "#91A2BA"
ADAPT_COLOR = "#F25F9B"
NONLINEAR_COLOR = "#7E6BE8"
SPIKE_COLOR = "#F6A928"

config.background_color = DARK_BG

DEFAULT_FRAME_WIDTH = 14.222222
CAPTION_WIDTH = 12.75
CAPTION_MAX_CHARS = 78
CONTENT_BOTTOM_Y = -config.frame_height / 2 + 1.55
LOGO_SAFE_LEFT_X = config.frame_width / 2 - 1.32
LOGO_SAFE_BOTTOM_Y = config.frame_height / 2 - 1.08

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

# TIME_SCALE controls pacing. Use 1.0 for fast storyboard renders and 7.0
# for the finished 6-10 minute classroom-paced video.
TIME_SCALE = 7.0


def rt(seconds: float) -> float:
    return seconds * TIME_SCALE


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

def reset_camera(scene: MovingCameraScene) -> None:
    scene.camera.frame.move_to(ORIGIN)
    scene.camera.frame.set(width=DEFAULT_FRAME_WIDTH)
    ensure_branding(scene)


def clear_scene(scene: Scene, run_time: float = 0.55) -> None:
    branding = getattr(scene, "_branding", None)
    mobs = [mob for mob in scene.mobjects if mob is not branding]
    if mobs:
        scene.play(*[FadeOut(mob) for mob in mobs], run_time=run_time)
    scene.clear()
    if branding is not None:
        scene.add(branding)
        scene.add_foreground_mobjects(branding)


def make_branding() -> Group:
    logo = ImageMobject(LINA_LOGO_PATH)
    logo.scale_to_fit_width(0.78)
    logo_backing = RoundedRectangle(
        width=logo.width + 0.14,
        height=logo.height + 0.14,
        corner_radius=0.06,
        stroke_width=0,
        fill_color=WHITE,
        fill_opacity=0.98,
    ).move_to(logo)
    return Group(logo_backing, logo).to_corner(UR, buff=0.16)


def ensure_branding(scene: Scene) -> None:
    existing = getattr(scene, "_branding", None)
    if existing is not None and existing in scene.mobjects:
        scene.add_foreground_mobjects(existing)
        return

    branding = existing or make_branding()
    scene._branding = branding
    scene.add(branding)
    scene.add_foreground_mobjects(branding)


def wrap_caption_text(text: str, max_chars: int = CAPTION_MAX_CHARS) -> str:
    chunks: list[str] = []
    for paragraph in text.split("\n"):
        chunks.extend(textwrap.wrap(paragraph, width=max_chars) or [""])
    return "\n".join(chunks)


def caption(text: str, font_size: int = 28, accent_color: str = VOLTAGE_COLOR) -> VGroup:
    wrapped = wrap_caption_text(text)
    txt = Text(wrapped, font_size=font_size, color=TEXT_COLOR, line_spacing=0.82)
    if txt.width > CAPTION_WIDTH - 0.6:
        txt.scale_to_fit_width(CAPTION_WIDTH - 0.6)
    height = max(0.92, txt.height + 0.34)
    panel = RoundedRectangle(
        width=CAPTION_WIDTH,
        height=height,
        corner_radius=0.12,
        color=accent_color,
        fill_color="#07101C",
        fill_opacity=0.90,
        stroke_width=1.8,
        stroke_opacity=0.85,
    ).to_edge(DOWN, buff=0.16)
    txt.move_to(panel.get_center())
    accent = Rectangle(
        width=0.07,
        height=height * 0.72,
        color=accent_color,
        fill_color=accent_color,
        fill_opacity=1,
        stroke_width=0,
    ).next_to(panel, LEFT, buff=-0.17)
    return VGroup(panel, accent, txt)


def replace_caption(
    scene: Scene,
    old_caption: VGroup,
    text: str,
    accent_color: str = VOLTAGE_COLOR,
    run_time: float = 0.45,
) -> VGroup:
    new_caption = caption(text, accent_color=accent_color)
    scene.remove(old_caption)
    scene.play(FadeIn(new_caption, shift=UP * 0.04), run_time=rt(run_time))
    return new_caption


def section_title(title: str, subtitle: str | None = None) -> VGroup:
    title_mob = Text(title, font_size=38, color=TEXT_COLOR, weight="BOLD", font=PROFESSIONAL_FONT)
    if subtitle is None:
        return VGroup(title_mob).to_edge(UP, buff=0.35)
    sub = Text(subtitle, font_size=24, color=DIM_TEXT, font=PROFESSIONAL_FONT)
    return VGroup(title_mob, sub).arrange(DOWN, buff=0.08).to_edge(UP, buff=0.28)


def side_note(text: str, color: str = TEXT_COLOR, font_size: int = 21, max_chars: int = 36) -> Text:
    note = Text(wrap_caption_text(text, max_chars=max_chars), font_size=font_size, color=color, line_spacing=0.82)
    if note.width > 3.9:
        note.scale_to_fit_width(3.9)
    return note


def fit_to_width(mobject: Mobject, max_width: float) -> Mobject:
    if mobject.width > max_width:
        mobject.scale_to_fit_width(max_width)
    return mobject


def safe_to_caption(mobject: Mobject, buff: float = 0.18) -> Mobject:
    min_y = CONTENT_BOTTOM_Y + buff
    if mobject.get_bottom()[1] < min_y:
        mobject.shift(UP * (min_y - mobject.get_bottom()[1]))
    return mobject


def keep_in_frame(
    mobject: Mobject,
    x_buff: float = 0.38,
    top_buff: float = 0.34,
    bottom_safe_y: float = CONTENT_BOTTOM_Y,
) -> Mobject:
    max_width = config.frame_width - 2 * x_buff
    max_height = config.frame_height / 2 - top_buff - bottom_safe_y
    if mobject.width > max_width:
        mobject.scale_to_fit_width(max_width)
    if mobject.height > max_height:
        mobject.scale_to_fit_height(max_height)

    left = -config.frame_width / 2 + x_buff
    right = config.frame_width / 2 - x_buff
    top = config.frame_height / 2 - top_buff
    if mobject.get_left()[0] < left:
        mobject.shift(RIGHT * (left - mobject.get_left()[0]))
    if mobject.get_right()[0] > right:
        mobject.shift(LEFT * (mobject.get_right()[0] - right))
    if mobject.get_top()[1] > top:
        mobject.shift(DOWN * (mobject.get_top()[1] - top))
    safe_to_caption(mobject)
    return mobject


def place_without_logo(mobject: Mobject, buff: float = 0.14) -> Mobject:
    if mobject.get_right()[0] > LOGO_SAFE_LEFT_X and mobject.get_top()[1] > LOGO_SAFE_BOTTOM_Y:
        mobject.shift(DOWN * (mobject.get_top()[1] - LOGO_SAFE_BOTTOM_Y + buff))
        safe_to_caption(mobject)
        if mobject.get_right()[0] > LOGO_SAFE_LEFT_X and mobject.get_top()[1] > LOGO_SAFE_BOTTOM_Y:
            mobject.shift(LEFT * (mobject.get_right()[0] - LOGO_SAFE_LEFT_X + buff))
    keep_in_frame(mobject)
    return mobject


def make_voltage_axes(
    width: float = 5.5,
    height: float = 3.0,
    x_range: Sequence[float] = (0, 1, 0.25),
    y_range: Sequence[float] = (-80, -40, 10),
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
        y_lab = MathTex(r"V_m(t)", font_size=24, color=TEXT_COLOR).next_to(axes.y_axis, UP, buff=0.08)
        x_lab = Text("time", font_size=18, color=DIM_TEXT, font=PROFESSIONAL_FONT).next_to(axes.x_axis, RIGHT, buff=0.08)
        group.add(y_lab, x_lab)
    group.axes = axes
    return group


def horizontal_line(
    axes: Axes,
    y: float,
    color: str,
    label: str | None = None,
    dashed: bool = True,
    stroke_width: float = 2.0,
) -> VGroup:
    x_min, x_max = axes.x_range[0], axes.x_range[1]
    line = DashedLine(axes.c2p(x_min, y), axes.c2p(x_max, y), color=color, stroke_width=stroke_width) if dashed else Line(
        axes.c2p(x_min, y), axes.c2p(x_max, y), color=color, stroke_width=stroke_width
    )
    group = VGroup(line)
    if label is not None:
        label_mob = MathTex(label, font_size=20, color=color).next_to(line, RIGHT, buff=0.08)
        safe_right = config.frame_width / 2 - 0.24
        if label_mob.get_right()[0] > safe_right:
            label_mob.move_to(axes.c2p(x_max, y) + LEFT * (label_mob.width / 2 + 0.12) + UP * 0.08)
        group.add(label_mob)
    return group


def make_trace_from_function(
    axes: Axes,
    fn: Callable[[float], float],
    t_min: float = 0.0,
    t_max: float = 1.0,
    n: int = 300,
    color: str = VOLTAGE_COLOR,
    stroke_width: float = 4.0,
) -> VMobject:
    ts = np.linspace(t_min, t_max, n)
    points = [axes.c2p(float(t), float(fn(float(t)))) for t in ts]
    curve = VMobject(color=color, stroke_width=stroke_width)
    curve.set_points_smoothly(points)
    return curve


def soft_glow(mobject: VMobject, color: str, layers: int = 4, max_width: float = 14) -> VGroup:
    copies = VGroup()
    for i in range(layers, 0, -1):
        copy = mobject.copy()
        copy.set_stroke(color=color, width=max_width * i / layers, opacity=0.07 * i)
        copy.set_fill(opacity=0)
        copies.add(copy)
    return copies


def spike_marker(radius: float = 0.13, color: str = SPIKE_COLOR) -> VGroup:
    dot = Circle(radius=radius, color=color, fill_color=color, fill_opacity=0.95, stroke_width=1.5)
    return VGroup(soft_glow(dot, color, layers=3, max_width=11), dot)


def make_point_neuron(center: np.ndarray = ORIGIN, scale: float = 1.0) -> VGroup:
    soma = Circle(radius=0.55, color=VOLTAGE_COLOR, fill_color="#13304C", fill_opacity=0.78, stroke_width=3).move_to(center)
    dendrites = VGroup()
    for angle in np.linspace(130, 230, 5):
        rad = np.deg2rad(angle)
        start = center + 0.48 * np.array([np.cos(rad), np.sin(rad), 0])
        mid = center + 1.05 * np.array([np.cos(rad), np.sin(rad), 0])
        end = center + 1.65 * np.array([np.cos(rad), np.sin(rad), 0]) + UP * 0.14 * np.sin(rad * 3)
        dend = CubicBezier(start, mid, mid + LEFT * 0.15, end).set_stroke(CURRENT_COLOR, width=3, opacity=0.82)
        dendrites.add(dend)
    axon = CubicBezier(center + RIGHT * 0.52, center + RIGHT * 1.3 + UP * 0.10, center + RIGHT * 2.4 + DOWN * 0.10, center + RIGHT * 3.3)
    axon.set_stroke(TEXT_COLOR, width=4, opacity=0.92)
    hillock = Dot(center + RIGHT * 0.62, radius=0.08, color=THRESHOLD_COLOR)
    neuron = VGroup(dendrites, soma, hillock, axon).scale(scale, about_point=center)
    neuron.soma = soma
    neuron.dendrites = dendrites
    neuron.hillock = hillock
    neuron.axon = axon
    return neuron


def lif_voltage_trace(
    t: float,
    pulses: Sequence[float],
    amplitudes: Sequence[float] | None = None,
    rest: float = -70,
    tau: float = 0.18,
) -> float:
    if amplitudes is None:
        amplitudes = [5.0] * len(pulses)
    value = rest
    for t0, amp in zip(pulses, amplitudes):
        if t >= t0:
            value += amp * np.exp(-(t - t0) / tau)
    return float(value)


def lif_reset_trace(
    t: float,
    pulses: Sequence[float],
    amplitudes: Sequence[float],
    rest: float = -70,
    threshold: float = -55,
    reset: float = -73,
    tau: float = 0.18,
) -> float:
    value = rest
    last_reset = 0.0
    for t0, amp in zip(pulses, amplitudes):
        if t0 > t:
            break
        value = rest + (value - rest) * np.exp(-(t0 - last_reset) / tau) + amp
        last_reset = t0
        if value >= threshold:
            value = reset
    return rest + (value - rest) * np.exp(-(t - last_reset) / tau)


def make_lif_pulse_trace(
    axes: Axes,
    pulses: Sequence[float],
    amplitudes: Sequence[float],
    rest: float = -70,
    tau: float = 0.18,
    t_min: float = 0.0,
    t_max: float = 1.0,
    color: str = VOLTAGE_COLOR,
    stroke_width: float = 4.0,
    samples_per_segment: int = 38,
) -> VMobject:
    points = []
    value = rest
    last_t = t_min

    def add_point(t: float, v: float) -> None:
        points.append(axes.c2p(float(t), float(v)))

    def add_decay(start: float, end: float, start_value: float) -> float:
        if end <= start:
            return start_value
        ts = np.linspace(start, end, samples_per_segment)
        values = rest + (start_value - rest) * np.exp(-(ts - start) / tau)
        for t_val, v_val in zip(ts, values):
            add_point(float(t_val), float(v_val))
        return float(values[-1])

    for pulse_t, amp in zip(pulses, amplitudes):
        if pulse_t < t_min or pulse_t > t_max:
            continue
        pre_value = add_decay(last_t, pulse_t, value)
        post_value = pre_value + amp
        add_point(pulse_t, pre_value)
        add_point(pulse_t, post_value)
        value = post_value
        last_t = pulse_t

    add_decay(last_t, t_max, value)
    trace = VMobject(color=color, stroke_width=stroke_width)
    trace.set_points_as_corners(points)
    return trace


def make_lif_threshold_reset_trace(
    axes: Axes,
    pulses: Sequence[float],
    amplitudes: Sequence[float],
    rest: float = -70,
    threshold: float = -55,
    reset: float = -73,
    tau: float = 0.18,
    t_min: float = 0.0,
    t_max: float = 1.0,
    color: str = VOLTAGE_COLOR,
    stroke_width: float = 4.0,
    samples_per_segment: int = 38,
) -> VMobject:
    points = []
    value = rest
    last_t = t_min

    def add_point(t: float, v: float) -> None:
        points.append(axes.c2p(float(t), float(v)))

    def add_decay(start: float, end: float, start_value: float) -> float:
        if end <= start:
            return start_value
        ts = np.linspace(start, end, samples_per_segment)
        values = rest + (start_value - rest) * np.exp(-(ts - start) / tau)
        for t_val, v_val in zip(ts, values):
            add_point(float(t_val), float(v_val))
        return float(values[-1])

    for pulse_t, amp in zip(pulses, amplitudes):
        if pulse_t < t_min or pulse_t > t_max:
            continue
        pre_value = add_decay(last_t, pulse_t, value)
        post_value = pre_value + amp
        add_point(pulse_t, pre_value)
        if post_value >= threshold:
            add_point(pulse_t, threshold)
            add_point(pulse_t, reset)
            value = reset
        else:
            add_point(pulse_t, post_value)
            value = post_value
        last_t = pulse_t

    add_decay(last_t, t_max, value)
    trace = VMobject(color=color, stroke_width=stroke_width)
    trace.set_points_as_corners(points)
    return trace


def make_constant_drive_reset_trace(
    axes: Axes,
    spike_times: Sequence[float],
    reset: float = -73,
    threshold: float = -55,
    tau: float = 0.13,
    t_min: float = 0.0,
    t_max: float = 1.0,
    color: str = VOLTAGE_COLOR,
    stroke_width: float = 4.0,
    samples_per_segment: int = 42,
) -> VMobject:
    points = []
    last_t = t_min
    value = reset
    first_interval = max(spike_times[0] - t_min, 0.05)
    exp_term = np.exp(-first_interval / tau)
    drive_equilibrium = (threshold - reset * exp_term) / (1 - exp_term)

    def add_point(t: float, v: float) -> None:
        points.append(axes.c2p(float(t), float(v)))

    def add_rise(start: float, end: float, start_value: float) -> float:
        if end <= start:
            return start_value
        ts = np.linspace(start, end, samples_per_segment)
        values = drive_equilibrium + (start_value - drive_equilibrium) * np.exp(-(ts - start) / tau)
        for t_val, v_val in zip(ts, values):
            add_point(float(t_val), float(v_val))
        return float(values[-1])

    for spike_t in spike_times:
        add_rise(last_t, spike_t, value)
        add_point(spike_t, threshold)
        add_point(spike_t, reset)
        value = reset
        last_t = spike_t

    add_rise(last_t, t_max, value)
    trace = VMobject(color=color, stroke_width=stroke_width)
    trace.set_points_as_corners(points)
    return trace


def make_spike_train(times: Sequence[float], x_min: float, x_max: float, y: float, color: str = SPIKE_COLOR) -> VGroup:
    group = VGroup()
    baseline = Line([x_min, y, 0], [x_max, y, 0], color=DIM_TEXT, stroke_width=1.5)
    group.add(baseline)
    for t in times:
        x = x_min + t * (x_max - x_min)
        group.add(Line([x, y - 0.16, 0], [x, y + 0.30, 0], color=color, stroke_width=4))
    return group


def make_text_box(lines: Sequence[str], color: str = TEXT_COLOR, font_size: int = 22, max_width: float = 4.5) -> VGroup:
    content = VGroup(
        *[Text(line, font_size=font_size, color=color, font=PROFESSIONAL_FONT) for line in lines]
    ).arrange(DOWN, buff=0.14)
    fit_to_width(content, max_width)
    rect = RoundedRectangle(
        width=content.width + 0.55,
        height=content.height + 0.42,
        corner_radius=0.12,
        color=DIM_TEXT,
        fill_color="#0D1A2A",
        fill_opacity=0.68,
        stroke_width=1.6,
    ).move_to(content)
    return VGroup(rect, content)


def make_equation_box(lines: Sequence[str], color: str = TEXT_COLOR, font_size: int = 28, max_width: float = 4.65) -> VGroup:
    eq = VGroup(*[MathTex(line, font_size=font_size, color=color) for line in lines]).arrange(DOWN, buff=0.18)
    fit_to_width(eq, max_width)
    rect = RoundedRectangle(
        width=eq.width + 0.60,
        height=eq.height + 0.46,
        corner_radius=0.12,
        color=DIM_TEXT,
        fill_color="#0D1A2A",
        fill_opacity=0.68,
        stroke_width=1.6,
    ).move_to(eq)
    return VGroup(rect, eq)


def make_rc_membrane_circuit() -> VGroup:
    left_x, right_x = -5.05, -1.25
    top_y, bottom_y = 1.22, -1.22
    cap_x, leak_x = -3.72, -2.28

    top_rail = Line([left_x, top_y, 0], [right_x, top_y, 0], color=DIM_TEXT, stroke_width=3)
    bottom_rail = Line([left_x, bottom_y, 0], [right_x, bottom_y, 0], color=DIM_TEXT, stroke_width=3)
    junctions = VGroup(*[
        Dot([x, y, 0], radius=0.055, color=TEXT_COLOR)
        for x in (left_x, cap_x, leak_x)
        for y in (top_y, bottom_y)
    ])

    capacitor = VGroup(
        Line([cap_x, top_y, 0], [cap_x, 0.42, 0], color=VOLTAGE_COLOR, stroke_width=4),
        Line([cap_x - 0.34, 0.42, 0], [cap_x + 0.34, 0.42, 0], color=VOLTAGE_COLOR, stroke_width=5),
        Line([cap_x - 0.34, -0.06, 0], [cap_x + 0.34, -0.06, 0], color=VOLTAGE_COLOR, stroke_width=5),
        Line([cap_x, -0.06, 0], [cap_x, bottom_y, 0], color=VOLTAGE_COLOR, stroke_width=4),
    )

    resistor_points = [[leak_x, top_y - 0.18, 0]]
    for k in range(1, 10):
        y = top_y - 0.18 - k * ((top_y - bottom_y - 0.36) / 10)
        resistor_points.append([leak_x + (0.22 if k % 2 else -0.22), y, 0])
    resistor_points.append([leak_x, bottom_y + 0.18, 0])
    resistor_line = VMobject(color=LEAK_COLOR, stroke_width=4)
    resistor_line.set_points_as_corners(resistor_points)
    resistor = VGroup(
        Line([leak_x, top_y, 0], [leak_x, top_y - 0.18, 0], color=LEAK_COLOR, stroke_width=4),
        resistor_line,
        Line([leak_x, bottom_y + 0.18, 0], [leak_x, bottom_y, 0], color=LEAK_COLOR, stroke_width=4),
    )

    current_arrow = Arrow([left_x - 1.18, top_y, 0], [left_x - 0.08, top_y, 0], color=CURRENT_COLOR, stroke_width=5, buff=0.02)
    current_label = MathTex(r"I(t)", font_size=31, color=CURRENT_COLOR).next_to(current_arrow, UP, buff=0.10)
    voltage_arrow = DoubleArrow(
        [left_x - 0.45, bottom_y, 0],
        [left_x - 0.45, top_y, 0],
        color=VOLTAGE_COLOR,
        stroke_width=3,
        buff=0.03,
        tip_length=0.14,
    )
    voltage_label = MathTex(r"V_m(t)", font_size=29, color=VOLTAGE_COLOR).next_to(voltage_arrow, LEFT, buff=0.10)
    polarity = VGroup(
        MathTex("+", font_size=24, color=VOLTAGE_COLOR).move_to([left_x - 0.72, top_y + 0.20, 0]),
        MathTex("-", font_size=24, color=VOLTAGE_COLOR).move_to([left_x - 0.72, bottom_y - 0.20, 0]),
    )
    labels = VGroup(
        MathTex(r"C_m", font_size=30, color=VOLTAGE_COLOR).next_to(capacitor, LEFT, buff=0.18),
        MathTex(r"R_m", font_size=30, color=LEAK_COLOR).next_to(resistor, RIGHT, buff=0.18),
        Text("intracellular node", font_size=18, color=TEXT_COLOR, font=PROFESSIONAL_FONT).next_to(top_rail, UP, buff=0.12).align_to(top_rail, LEFT),
        Text("extracellular reference", font_size=18, color=DIM_TEXT, font=PROFESSIONAL_FONT).next_to(bottom_rail, DOWN, buff=0.14).align_to(bottom_rail, LEFT),
        MathTex(r"E_L \approx V_{\mathrm{rest}}", font_size=24, color=LEAK_COLOR).next_to(bottom_rail, DOWN, buff=0.47).align_to(bottom_rail, RIGHT),
    )

    passive = VGroup(top_rail, bottom_rail, junctions, capacitor, resistor, voltage_arrow, voltage_label, polarity, labels)
    circuit = VGroup(passive, current_arrow, current_label)
    circuit.passive = passive
    circuit.current_arrow = current_arrow
    circuit.current_label = current_label
    keep_in_frame(circuit, x_buff=0.28)
    return circuit


# -----------------------------------------------------------------------------
# Scene functions
# -----------------------------------------------------------------------------

def play_opening_intuition(scene: MovingCameraScene, clear: bool = False) -> None:
    reset_camera(scene)
    title = section_title("Integrate-and-fire neurons", "A compact model of spike timing")
    neuron = make_point_neuron(center=LEFT * 2.6 + DOWN * 0.25, scale=1.05)
    axes_group = make_voltage_axes(width=4.7, height=2.55, y_range=(-78, -48, 10)).to_edge(RIGHT, buff=0.8).shift(UP * 0.20)
    axes = axes_group.axes
    threshold = horizontal_line(axes, -55, THRESHOLD_COLOR, r"\theta", dashed=True)
    rest = horizontal_line(axes, -70, LEAK_COLOR, r"V_{\mathrm{rest}}", dashed=False)
    pulses = [0.08, 0.20, 0.35, 0.48, 0.59]
    trace = make_lif_threshold_reset_trace(
        axes,
        pulses,
        [3.6, 4.0, 4.5, 5.4, 10.6],
        threshold=-55,
        reset=-73,
        tau=0.17,
        color=VOLTAGE_COLOR,
        stroke_width=4,
    )
    spike = spike_marker(0.12).move_to(axes.c2p(0.59, -55))
    question = Text(
        "How does continuous input\nbecome spike times?",
        font_size=28,
        color=TEXT_COLOR,
        line_spacing=0.9,
        font=PROFESSIONAL_FONT,
    ).move_to(LEFT * 2.90 + UP * 1.95)
    cap = caption(
        "Integrate-and-fire models replace the detailed action-potential waveform with a threshold rule for spike timing.",
        accent_color=VOLTAGE_COLOR,
    )

    input_paths = [
        Line(LEFT * 5.7 + UP * 1.6, neuron.dendrites[i % len(neuron.dendrites)].get_end())
        for i in range(5)
    ]
    dots = VGroup(*[Dot(path.get_start(), radius=0.065, color=CURRENT_COLOR) for path in input_paths])
    scene.play(FadeIn(title), FadeIn(cap), Create(neuron), run_time=rt(1.2))
    scene.add(dots)
    scene.play(
        LaggedStart(*[MoveAlongPath(dot, path) for dot, path in zip(dots, input_paths)], lag_ratio=0.13),
        run_time=rt(2.0),
        rate_func=smooth,
    )
    scene.play(FadeIn(axes_group), Create(rest), Create(threshold), run_time=rt(0.9))
    scene.play(Create(trace), FadeIn(spike), ShowPassingFlash(neuron.axon.copy().set_stroke(SPIKE_COLOR, width=8), time_width=0.25), run_time=rt(1.6))
    cap = replace_caption(
        scene,
        cap,
        "The central idea: voltage integrates input, leak pulls voltage back toward V_rest, and threshold creates a spike time.",
        accent_color=THRESHOLD_COLOR,
    )
    scene.play(Write(question), run_time=rt(1.0))
    scene.wait(rt(0.65))
    if clear:
        clear_scene(scene)


def play_rc_membrane_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    reset_camera(scene)
    title = section_title("The membrane as an RC circuit", "Passive membrane properties set the voltage dynamics")
    circuit = make_rc_membrane_circuit()

    equation = make_equation_box([
        r"C_m \frac{dV_m}{dt} = -g_L(V_m - E_L) + I(t)",
        r"\tau_m = R_m C_m = \frac{C_m}{g_L}",
    ], font_size=27, max_width=4.95).to_edge(RIGHT, buff=0.62).shift(UP * 0.35)
    place_without_logo(equation)
    cap = caption(
        "The passive cell membrane behaves like a capacitor in parallel with a leak conductance.",
        accent_color=MEMBRANE,
    )

    scene.play(FadeIn(title), FadeIn(cap), run_time=rt(0.7))
    scene.play(FadeIn(circuit.passive), GrowArrow(circuit.current_arrow), FadeIn(circuit.current_label), run_time=rt(1.5))
    cap = replace_caption(
        scene,
        cap,
        "Kirchhoff's current law says incoming current either charges the membrane capacitance or exits through leak channels.",
        accent_color=CURRENT_COLOR,
    )
    scene.play(FadeIn(equation, shift=UP * 0.1), run_time=rt(1.1))
    cap = replace_caption(
        scene,
        cap,
        "The membrane time constant tau_m equals R times C, and controls how quickly voltage changes.",
        accent_color=VOLTAGE_COLOR,
    )
    scene.wait(rt(0.75))
    if clear:
        clear_scene(scene)


def play_exponential_leak_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    reset_camera(scene)
    title = section_title("Leak creates exponential relaxation", "Voltage forgets its initial condition over time")
    axes_group = make_voltage_axes(width=7.2, height=3.5, y_range=(-78, -48, 10)).to_edge(LEFT, buff=0.75).shift(UP * 0.15)
    axes = axes_group.axes
    rest = horizontal_line(axes, -70, LEAK_COLOR, r"V_{\mathrm{rest}}", dashed=False)
    fast = make_trace_from_function(axes, lambda t: -70 + 18 * np.exp(-t / 0.12), color=CURRENT_COLOR, stroke_width=4)
    slow = make_trace_from_function(axes, lambda t: -70 + 18 * np.exp(-t / 0.34), color=VOLTAGE_COLOR, stroke_width=4)
    tau_line = DashedLine(axes.c2p(0.12, -70), axes.c2p(0.12, -52), color=CURRENT_COLOR, stroke_width=2)
    tau_label = MathTex(r"t=\tau_m", font_size=22, color=CURRENT_COLOR).next_to(tau_line, UP, buff=0.05)
    legend = VGroup(
        MathTex(r"\mathrm{short}\ \tau_m:\ \mathrm{fast\ decay}", font_size=26, color=CURRENT_COLOR),
        MathTex(r"\mathrm{long}\ \tau_m:\ \mathrm{slow\ decay}", font_size=26, color=VOLTAGE_COLOR),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).to_edge(RIGHT, buff=0.9).shift(UP * 1.0)
    equation = make_equation_box([
        r"V_m(t)-E_L = [V_m(0)-E_L]e^{-t/\tau_m}",
        r"e^{-1}\approx 36.8\%",
    ], color=TEXT_COLOR, font_size=27, max_width=4.65).next_to(legend, DOWN, buff=0.55)
    place_without_logo(equation)
    cap = caption(
        "Without input, a displaced membrane voltage relaxes exponentially back toward rest.",
        accent_color=LEAK_COLOR,
    )

    scene.play(FadeIn(title), FadeIn(cap), run_time=rt(0.7))
    scene.play(FadeIn(axes_group), Create(rest), run_time=rt(0.8))
    scene.play(Create(fast), Create(slow), FadeIn(legend), run_time=rt(1.7))
    scene.play(Create(tau_line), FadeIn(tau_label), FadeIn(equation, shift=UP * 0.1), run_time=rt(1.0))
    cap = replace_caption(
        scene,
        cap,
        "Because old voltage deviations decay, simulations often ignore an initial transient before measuring steady-state behavior.",
        accent_color=THRESHOLD_COLOR,
    )
    scene.wait(rt(0.8))
    if clear:
        clear_scene(scene)


def play_pulse_integration_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    reset_camera(scene)
    title = section_title("Leaky integration of synaptic pulses", "Input spikes cause voltage jumps, then exponential leak")
    axes_group = make_voltage_axes(width=8.2, height=3.25, y_range=(-76, -48, 7)).to_edge(LEFT, buff=0.72).shift(UP * 0.20)
    axes = axes_group.axes
    rest = horizontal_line(axes, -70, LEAK_COLOR, r"V_{\mathrm{rest}}", dashed=False)
    threshold = horizontal_line(axes, -55, THRESHOLD_COLOR, r"\theta", dashed=True)
    pulses = [0.08, 0.19, 0.31, 0.52, 0.64]
    amps = [4.2, 4.5, 5.1, 4.0, 4.6]
    trace = make_lif_pulse_trace(axes, pulses, amps, tau=0.17, color=VOLTAGE_COLOR, stroke_width=4.2)
    spike_train = make_spike_train(pulses, axes.c2p(0, -48)[0], axes.c2p(1, -48)[0], axes.c2p(0, -48)[1] + 0.55, CURRENT_COLOR)
    spike_label = Text(
        "presynaptic input pulses",
        font_size=20,
        color=CURRENT_COLOR,
        font=PROFESSIONAL_FONT,
    ).next_to(spike_train, DOWN, buff=0.08).align_to(spike_train, LEFT).shift(RIGHT * 0.72)
    equation = make_text_box([
        "input spikes -> V_m jumps upward",
        "between pulses: exponential leak",
        "older inputs decay toward V_rest",
    ], font_size=21, max_width=3.95).to_edge(RIGHT, buff=0.72).shift(UP * 0.8)
    place_without_logo(equation)
    no_spike_text = VGroup(
        Text("Threshold not reached", font_size=20, color=THRESHOLD_COLOR, weight="BOLD", font=PROFESSIONAL_FONT),
        Text("No output spike emitted", font_size=18, color=TEXT_COLOR, font=PROFESSIONAL_FONT),
    ).arrange(DOWN, buff=0.08)
    no_spike_back = RoundedRectangle(
        width=no_spike_text.width + 0.42,
        height=no_spike_text.height + 0.30,
        corner_radius=0.10,
        color=THRESHOLD_COLOR,
        fill_color="#0D1A2A",
        fill_opacity=0.70,
        stroke_width=1.2,
    ).move_to(no_spike_text)
    no_spike = VGroup(no_spike_back, no_spike_text).to_edge(RIGHT, buff=0.78).shift(DOWN * 0.42)
    cap = caption(
        "In the LIF model, a presynaptic action potential can be approximated as a brief pulse that bumps voltage upward.",
        accent_color=CURRENT_COLOR,
    )

    scene.play(FadeIn(title), FadeIn(cap), run_time=rt(0.7))
    scene.play(FadeIn(axes_group), Create(rest), Create(threshold), FadeIn(spike_train), FadeIn(spike_label), run_time=rt(1.1))
    scene.play(Create(trace), run_time=rt(1.8))
    cap = replace_caption(
        scene,
        cap,
        "Leaky integration means recent inputs matter most: older bumps are still present, but exponentially smaller.",
        accent_color=VOLTAGE_COLOR,
    )
    scene.play(FadeIn(equation, shift=UP * 0.1), FadeIn(no_spike, shift=UP * 0.06), run_time=rt(0.9))
    scene.wait(rt(0.8))
    if clear:
        clear_scene(scene)


def play_threshold_reset_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    reset_camera(scene)
    title = section_title("Threshold and reset", "The spike waveform is replaced by a spike time")
    axes_group = make_voltage_axes(width=8.3, height=3.45, y_range=(-78, -48, 7)).to_edge(LEFT, buff=0.72).shift(UP * 0.18)
    axes = axes_group.axes
    rest = horizontal_line(axes, -70, LEAK_COLOR, r"V_{\mathrm{rest}}", dashed=False)
    threshold = horizontal_line(axes, -55, THRESHOLD_COLOR, r"\theta", dashed=True)
    reset = horizontal_line(axes, -73, RESET_COLOR, r"V_{\mathrm{reset}}", dashed=True)
    pulses = [0.05, 0.14, 0.23, 0.32, 0.49, 0.58, 0.67, 0.80]
    amps = [4.0, 5.0, 5.4, 9.4, 5.4, 5.8, 10.2, 4.0]
    trace = make_lif_threshold_reset_trace(
        axes,
        pulses,
        amps,
        threshold=-55,
        reset=-73,
        tau=0.17,
        color=VOLTAGE_COLOR,
        stroke_width=4.0,
    )
    spike_times = [0.32, 0.67]
    spikes = VGroup(*[spike_marker(0.12).move_to(axes.c2p(t, -55)) for t in spike_times])
    output_train = make_spike_train(spike_times, axes.c2p(0, -48)[0], axes.c2p(1, -48)[0], axes.c2p(0, -48)[1] + 0.42, SPIKE_COLOR)
    output_label = Text(
        "output spike train",
        font_size=20,
        color=SPIKE_COLOR,
        font=PROFESSIONAL_FONT,
    ).next_to(output_train, DOWN, buff=0.08).align_to(output_train, LEFT).shift(RIGHT * 0.72)
    rule = make_equation_box([
        r"V_m(t)\ge \theta \Rightarrow \text{emit spike}",
        r"V_m \leftarrow V_{\mathrm{reset}}",
    ], color=TEXT_COLOR, font_size=27, max_width=4.25).to_edge(RIGHT, buff=0.70).shift(UP * 0.75)
    place_without_logo(rule)
    cap = caption(
        "When voltage reaches threshold, the model emits a spike at that time and immediately resets the voltage.",
        accent_color=THRESHOLD_COLOR,
    )

    scene.play(FadeIn(title), FadeIn(cap), run_time=rt(0.7))
    scene.play(FadeIn(axes_group), Create(rest), Create(threshold), Create(reset), FadeIn(output_train), FadeIn(output_label), run_time=rt(1.1))
    scene.play(Create(trace), FadeIn(spikes, lag_ratio=0.25), run_time=rt(1.9))
    scene.play(FadeIn(rule, shift=UP * 0.1), run_time=rt(0.9))
    cap = replace_caption(
        scene,
        cap,
        "LIF keeps the timing of action potentials while discarding the detailed spike shape.",
        accent_color=SPIKE_COLOR,
    )
    scene.wait(rt(0.75))
    if clear:
        clear_scene(scene)


def play_constant_current_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    reset_camera(scene)
    title = section_title("Continuous input can produce periodic firing", "A constant drive creates a new equilibrium")
    left_axes_group = make_voltage_axes(width=5.2, height=2.65, y_range=(-76, -48, 7)).to_edge(LEFT, buff=0.7).shift(UP * 0.42)
    left_axes = left_axes_group.axes
    right_axes_group = make_voltage_axes(width=5.2, height=2.65, y_range=(-76, -48, 7)).to_edge(RIGHT, buff=0.7).shift(UP * 0.42)
    right_axes = right_axes_group.axes
    for axes in (left_axes, right_axes):
        axes_group = left_axes_group if axes is left_axes else right_axes_group
        axes_group.add(horizontal_line(axes, -55, THRESHOLD_COLOR, r"\theta", dashed=True))
        axes_group.add(horizontal_line(axes, -70, LEAK_COLOR, r"V_{\mathrm{rest}}", dashed=False))
    left_trace = make_trace_from_function(left_axes, lambda t: -70 + 9.5 * (1 - np.exp(-t / 0.24)), color=CURRENT_COLOR, stroke_width=4)
    spike_times = [0.25, 0.52, 0.79]
    right_trace = make_constant_drive_reset_trace(right_axes, spike_times, color=VOLTAGE_COLOR, stroke_width=4)
    spikes = VGroup(*[spike_marker(0.10).move_to(right_axes.c2p(t, -55)) for t in spike_times])
    labels = VGroup(
        MathTex(r"\mathrm{weak}\ I_0:\ \mathrm{no\ spikes}", font_size=27, color=CURRENT_COLOR).next_to(left_axes_group, UP, buff=0.2),
        MathTex(r"\mathrm{strong}\ I_0:\ \mathrm{periodic\ spikes}", font_size=27, color=VOLTAGE_COLOR).next_to(right_axes_group, UP, buff=0.2),
    )
    f_i_axes = Axes(
        x_range=[0, 1, 0.25],
        y_range=[0, 1, 0.25],
        x_length=3.0,
        y_length=1.10,
        tips=False,
        axis_config={"color": DIM_TEXT, "stroke_width": 2, "include_numbers": False},
    ).move_to(DOWN * 1.58)
    f_i_curve = make_trace_from_function(f_i_axes, lambda x: max(0, 0.95 * np.sqrt(max(x - 0.28, 0) / 0.72)), color=SPIKE_COLOR, stroke_width=3.5)
    f_i_label = MathTex(r"f-I:\ \mathrm{current}\rightarrow\mathrm{rate}", font_size=22, color=SPIKE_COLOR).next_to(f_i_axes, UP, buff=0.10)
    cap = caption(
        "A constant depolarizing input shifts the passive equilibrium upward. If threshold is crossed repeatedly, the neuron fires periodically.",
        accent_color=CURRENT_COLOR,
    )

    scene.play(FadeIn(title), FadeIn(cap), run_time=rt(0.7))
    scene.play(FadeIn(left_axes_group), FadeIn(right_axes_group), FadeIn(labels), run_time=rt(1.0))
    scene.play(Create(left_trace), Create(right_trace), FadeIn(spikes, lag_ratio=0.2), run_time=rt(1.8))
    scene.play(FadeIn(f_i_axes), Create(f_i_curve), FadeIn(f_i_label), run_time=rt(1.1))
    cap = replace_caption(
        scene,
        cap,
        "This is why current-clamp experiments can estimate model parameters such as tau_m and the threshold current.",
        accent_color=SPIKE_COLOR,
    )
    scene.wait(rt(0.75))
    if clear:
        clear_scene(scene)


def play_lif_block_and_limitations(scene: MovingCameraScene, clear: bool = False) -> None:
    reset_camera(scene)
    title = section_title("LIF as a linear system plus a nonlinear reset")
    y = 0.8
    input_label = MathTex(r"I(t)", font_size=32, color=CURRENT_COLOR).move_to(LEFT * 5.7 + UP * y)
    integrator = RoundedRectangle(width=2.2, height=1.2, corner_radius=0.12, color=VOLTAGE_COLOR, fill_color=VOLTAGE_COLOR, fill_opacity=0.12, stroke_width=2.5).move_to(LEFT * 2.9 + UP * y)
    integrator_text = Text("leaky\nintegrator", font_size=25, color=VOLTAGE_COLOR, line_spacing=0.78, font=PROFESSIONAL_FONT).move_to(integrator)
    threshold = RoundedRectangle(width=2.0, height=1.2, corner_radius=0.12, color=THRESHOLD_COLOR, fill_color=THRESHOLD_COLOR, fill_opacity=0.12, stroke_width=2.5).move_to(LEFT * 0.25 + UP * y)
    threshold_text = Text("threshold\nfire", font_size=25, color=THRESHOLD_COLOR, line_spacing=0.78, font=PROFESSIONAL_FONT).move_to(threshold)
    output = Text("spikes", font_size=28, color=SPIKE_COLOR, font=PROFESSIONAL_FONT).move_to(RIGHT * 2.35 + UP * y)
    reset_box = RoundedRectangle(width=2.0, height=0.9, corner_radius=0.12, color=RESET_COLOR, fill_color=RESET_COLOR, fill_opacity=0.12, stroke_width=2.5).move_to(LEFT * 0.25 + DOWN * 0.9)
    reset_text = Text("reset", font_size=25, color=RESET_COLOR, font=PROFESSIONAL_FONT).move_to(reset_box)
    arrows = VGroup(
        Arrow(input_label.get_right(), integrator.get_left(), color=TEXT_COLOR, buff=0.12),
        Arrow(integrator.get_right(), threshold.get_left(), color=TEXT_COLOR, buff=0.12),
        Arrow(threshold.get_right(), output.get_left(), color=TEXT_COLOR, buff=0.12),
        Arrow(threshold.get_bottom(), reset_box.get_top(), color=RESET_COLOR, buff=0.12),
        Arrow(reset_box.get_left(), integrator.get_bottom(), color=RESET_COLOR, buff=0.12),
    )
    block = VGroup(input_label, integrator, integrator_text, threshold, threshold_text, output, reset_box, reset_text, arrows)
    limitations = VGroup(
        Text("What basic LIF omits", font_size=25, color=TEXT_COLOR, weight="BOLD", font=PROFESSIONAL_FONT),
        Text("adaptation", font_size=21, color=ADAPT_COLOR, font=PROFESSIONAL_FONT),
        Text("refractoriness", font_size=21, color=RESET_COLOR, font=PROFESSIONAL_FONT),
        Text("bursting", font_size=21, color=SPIKE_COLOR, font=PROFESSIONAL_FONT),
        Text("dendritic space and shunting", font_size=21, color=CURRENT_COLOR, font=PROFESSIONAL_FONT),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).to_edge(RIGHT, buff=0.65).shift(DOWN * 0.8)
    cap = caption(
        "The LIF neuron is linear while voltage stays below threshold; the spike-and-reset rule is the nonlinearity.",
        accent_color=VOLTAGE_COLOR,
    )

    scene.play(FadeIn(title), FadeIn(cap), run_time=rt(0.7))
    scene.play(FadeIn(block), run_time=rt(1.4))
    cap = replace_caption(
        scene,
        cap,
        "This compact architecture is useful, but it intentionally leaves out many biological processes.",
        accent_color=RESET_COLOR,
    )
    scene.play(FadeIn(limitations, lag_ratio=0.12), run_time=rt(1.2))
    scene.wait(rt(0.85))
    if clear:
        clear_scene(scene)


def play_nonlinear_and_adaptive_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    reset_camera(scene)
    title = section_title("Beyond LIF: nonlinear and adaptive models")
    axes = Axes(
        x_range=[-75, -45, 10],
        y_range=[-2, 12, 4],
        x_length=5.2,
        y_length=3.0,
        tips=False,
        axis_config={"color": DIM_TEXT, "stroke_width": 2, "include_numbers": False},
    ).to_edge(LEFT, buff=0.9).shift(UP * 0.45)
    axes_labels = VGroup(
        MathTex(r"V_m", font_size=24, color=DIM_TEXT).next_to(axes.x_axis, RIGHT, buff=0.08),
        MathTex(r"f(V_m)", font_size=24, color=TEXT_COLOR).next_to(axes.y_axis, UP, buff=0.08),
    )
    lif_line = make_trace_from_function(axes, lambda x: 0.12 * (x + 70), t_min=-75, t_max=-45, color=LEAK_COLOR, stroke_width=4)
    eif_curve = make_trace_from_function(
        axes,
        lambda x: 0.10 * (x + 70) + 1.2 * np.exp((x + 55) / 3.2),
        t_min=-75,
        t_max=-47,
        color=NONLINEAR_COLOR,
        stroke_width=4,
    )
    rheobase = DashedLine(axes.c2p(-56, -2), axes.c2p(-56, 10), color=THRESHOLD_COLOR, stroke_width=2)
    legend = VGroup(
        Text("LIF: linear leak", font_size=21, color=LEAK_COLOR, font=PROFESSIONAL_FONT),
        Text("EIF: rapid nonlinear rise near threshold", font_size=21, color=NONLINEAR_COLOR, font=PROFESSIONAL_FONT),
        Text("rheobase threshold", font_size=21, color=THRESHOLD_COLOR, font=PROFESSIONAL_FONT),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).to_edge(RIGHT, buff=0.75).shift(UP * 1.25)
    equation = make_equation_box([
        r"C_m \frac{dV_m}{dt} = f(V_m) + I(t) - w",
        r"\tau_w \frac{dw}{dt} = a(V_m - E_L) - w",
        r"\text{spike} \Rightarrow w \leftarrow w + b",
    ], font_size=26, max_width=4.85).next_to(legend, DOWN, buff=0.45)
    place_without_logo(equation)
    adaptation_text = VGroup(
        MathTex(r"\mathrm{adaptation\ current}\ w", font_size=24, color=ADAPT_COLOR),
        MathTex(r"\mathrm{slows\ repeated\ firing}", font_size=24, color=ADAPT_COLOR),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
    fit_to_width(adaptation_text, 3.35)
    adaptation_box = RoundedRectangle(
        width=adaptation_text.width + 0.42,
        height=adaptation_text.height + 0.28,
        corner_radius=0.08,
        color=ADAPT_COLOR,
        fill_color=ADAPT_COLOR,
        fill_opacity=0.08,
        stroke_width=1.6,
    )
    adaptation = VGroup(
        adaptation_box,
        adaptation_text,
    )
    adaptation_text.move_to(adaptation_box)
    adaptation.next_to(axes, DOWN, buff=0.34).align_to(axes, LEFT).shift(RIGHT * 0.35)
    safe_to_caption(adaptation, buff=0.24)
    cap = caption(
        "Nonlinear integrate-and-fire models replace the simple linear voltage term with a more realistic function f(V).",
        accent_color=NONLINEAR_COLOR,
    )

    scene.play(FadeIn(title), FadeIn(cap), run_time=rt(0.7))
    scene.play(FadeIn(axes), FadeIn(axes_labels), Create(lif_line), run_time=rt(1.0))
    scene.play(Create(eif_curve), Create(rheobase), FadeIn(legend), run_time=rt(1.4))
    cap = replace_caption(
        scene,
        cap,
        "Exponential IF adds a sharp rise near threshold; AdEx adds an adaptation current that remembers recent spikes.",
        accent_color=ADAPT_COLOR,
    )
    scene.play(FadeIn(equation), FadeIn(adaptation), run_time=rt(1.3))
    scene.wait(rt(0.85))
    if clear:
        clear_scene(scene)


def play_snn_bridge_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    reset_camera(scene)
    title = section_title("Bridge to spiking neural networks", "Rates can approximate analog activations")
    ann = VGroup(
        RoundedRectangle(width=2.4, height=1.2, corner_radius=0.12, color=NONLINEAR_COLOR, fill_color=NONLINEAR_COLOR, fill_opacity=0.12, stroke_width=2.4),
        Text("ANN unit\nReLU output", font_size=24, color=NONLINEAR_COLOR, line_spacing=0.82, font=PROFESSIONAL_FONT),
    )
    ann[1].move_to(ann[0])
    ann.move_to(LEFT * 3.8 + UP * 0.65)
    snn = VGroup(
        RoundedRectangle(width=2.4, height=1.2, corner_radius=0.12, color=SPIKE_COLOR, fill_color=SPIKE_COLOR, fill_opacity=0.12, stroke_width=2.4),
        Text("SNN neuron\nspike count", font_size=24, color=SPIKE_COLOR, line_spacing=0.82, font=PROFESSIONAL_FONT),
    )
    snn[1].move_to(snn[0])
    snn.move_to(RIGHT * 3.8 + UP * 0.65)
    arrow = Arrow(ann.get_right(), snn.get_left(), color=TEXT_COLOR, buff=0.16)
    rate_code = Text("match firing rate to activation", font_size=24, color=TEXT_COLOR, font=PROFESSIONAL_FONT).next_to(arrow, UP, buff=0.22)

    left_train = make_spike_train([0.15, 0.40, 0.73], -5.0, -2.6, -1.0, SPIKE_COLOR)
    right_train = make_spike_train([0.07, 0.20, 0.33, 0.49, 0.65, 0.82, 0.93], 2.6, 5.0, -1.0, SPIKE_COLOR)
    train_labels = VGroup(
        Text("lower activation", font_size=21, color=DIM_TEXT, font=PROFESSIONAL_FONT).next_to(left_train, DOWN, buff=0.18),
        Text("higher activation", font_size=21, color=DIM_TEXT, font=PROFESSIONAL_FONT).next_to(right_train, DOWN, buff=0.18),
    )
    warning = VGroup(
        Text("Important limitation", font_size=24, color=RESET_COLOR, weight="BOLD", font=PROFESSIONAL_FONT),
        Text("SNN conversion often uses simplified point neurons,\nnot full biological neurons.", font_size=22, color=TEXT_COLOR, line_spacing=0.86, font=PROFESSIONAL_FONT),
    ).arrange(DOWN, buff=0.14).to_edge(DOWN, buff=1.25)
    cap = caption(
        "Spiking neural networks use events instead of continuous activations, often with rate codes or event-driven computation.",
        accent_color=SPIKE_COLOR,
    )

    scene.play(FadeIn(title), FadeIn(cap), run_time=rt(0.7))
    scene.play(FadeIn(ann), GrowArrow(arrow), FadeIn(rate_code), FadeIn(snn), run_time=rt(1.4))
    scene.play(FadeIn(left_train), FadeIn(right_train), FadeIn(train_labels), run_time=rt(1.2))
    cap = replace_caption(
        scene,
        cap,
        "This is a bridge to neuromorphic computing, but biological realism remains limited unless richer dynamics are added.",
        accent_color=RESET_COLOR,
    )
    scene.play(FadeIn(warning, shift=UP * 0.1), run_time=rt(1.0))
    scene.wait(rt(0.8))
    if clear:
        clear_scene(scene)


def play_closing_summary_scene(scene: MovingCameraScene, clear: bool = False) -> None:
    reset_camera(scene)
    title = section_title("Closing summary")
    items = [
        ("RC membrane", MEMBRANE),
        ("exponential leak", LEAK_COLOR),
        ("pulse input", CURRENT_COLOR),
        ("integration", VOLTAGE_COLOR),
        ("threshold", THRESHOLD_COLOR),
        ("spike + reset", SPIKE_COLOR),
        ("model variants", NONLINEAR_COLOR),
    ]
    boxes = VGroup()
    for label, color in items:
        box = RoundedRectangle(width=1.45, height=0.95, corner_radius=0.12, color=color, fill_color=color, fill_opacity=0.11, stroke_width=2.2)
        text = Text(label, font_size=18, color=color, line_spacing=0.8, font=PROFESSIONAL_FONT).move_to(box)
        if text.width > box.width - 0.16:
            text.scale_to_fit_width(box.width - 0.16)
        boxes.add(VGroup(box, text))
    boxes.arrange(RIGHT, buff=0.22).move_to(UP * 0.65)
    arrows = VGroup(*[
        Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), color=DIM_TEXT, buff=0.06, max_tip_length_to_length_ratio=0.25)
        for i in range(len(boxes) - 1)
    ])
    final_text = Text(
        "Integrate-and-fire models are minimal spike-timing machines:\n"
        "useful because they keep the causal structure of input, voltage, threshold, and reset.",
        font_size=29,
        color=TEXT_COLOR,
        line_spacing=0.9,
        font=PROFESSIONAL_FONT,
    ).move_to(DOWN * 1.15)
    cap = caption(
        "The model is simple by design: it preserves spike timing while abstracting away detailed biophysics.",
        accent_color=VOLTAGE_COLOR,
    )

    scene.play(FadeIn(title), FadeIn(cap), run_time=rt(0.7))
    scene.play(FadeIn(boxes, lag_ratio=0.08), run_time=rt(1.2))
    scene.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.08), run_time=rt(0.9))
    scene.play(FadeIn(final_text, shift=UP * 0.1), run_time=rt(1.0))
    scene.wait(rt(1.0))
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
    acknowledgement.move_to(UP * 0.35)

    credits = VGroup(
        Text("Credits", font_size=18, color=FINAL_MUTED_TEXT_COLOR, font=PROFESSIONAL_FONT),
        Text(CREDIT_LINE, font_size=23, color=FINAL_TEXT_COLOR, font=PROFESSIONAL_FONT),
    ).arrange(DOWN, buff=0.10)
    if credits.width > 9.8:
        credits.scale_to_fit_width(9.8)
    credits.move_to(DOWN * 1.02)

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
# Scene classes
# -----------------------------------------------------------------------------

class NeuroScene(MovingCameraScene):
    def setup(self):
        super().setup()
        self.camera.background_color = DARK_BG


class OpeningIntuitionScene(NeuroScene):
    def construct(self):
        play_opening_intuition(self)


class RCMembraneScene(NeuroScene):
    def construct(self):
        play_rc_membrane_scene(self)


class ExponentialLeakScene(NeuroScene):
    def construct(self):
        play_exponential_leak_scene(self)


class PulseIntegrationScene(NeuroScene):
    def construct(self):
        play_pulse_integration_scene(self)


class ThresholdResetScene(NeuroScene):
    def construct(self):
        play_threshold_reset_scene(self)


class ConstantCurrentScene(NeuroScene):
    def construct(self):
        play_constant_current_scene(self)


class LIFBlockLimitationsScene(NeuroScene):
    def construct(self):
        play_lif_block_and_limitations(self)


class NonlinearAdaptiveScene(NeuroScene):
    def construct(self):
        play_nonlinear_and_adaptive_scene(self)


class SNNBridgeScene(NeuroScene):
    def construct(self):
        play_snn_bridge_scene(self)


class ClosingSummaryScene(NeuroScene):
    def construct(self):
        play_closing_summary_scene(self)


class FundingAcknowledgementScene(NeuroScene):
    def construct(self):
        play_funding_acknowledgement_scene(self)


class FullIntegrateAndFireVideo(NeuroScene):
    def construct(self):
        play_opening_intuition(self, clear=True)
        play_rc_membrane_scene(self, clear=True)
        play_exponential_leak_scene(self, clear=True)
        play_pulse_integration_scene(self, clear=True)
        play_threshold_reset_scene(self, clear=True)
        play_constant_current_scene(self, clear=True)
        play_lif_block_and_limitations(self, clear=True)
        play_nonlinear_and_adaptive_scene(self, clear=True)
        play_closing_summary_scene(self, clear=True)
        play_funding_acknowledgement_scene(self, clear=False)


SCENE_ORDER = [
    "OpeningIntuitionScene",
    "RCMembraneScene",
    "ExponentialLeakScene",
    "PulseIntegrationScene",
    "ThresholdResetScene",
    "ConstantCurrentScene",
    "LIFBlockLimitationsScene",
    "NonlinearAdaptiveScene",
    "ClosingSummaryScene",
    "FundingAcknowledgementScene",
]
