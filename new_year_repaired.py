#!/usr/bin/env python3
"""
Silent, deterministic 12-second New Year particle animation.
1920x1080, 30 fps, 360 frames, MP4V.

Usage:
    python new_year.py celebration.mp4
    python new_year.py celebration.mp4 --preview
    python new_year.py celebration.mp4 --preview 0 60 135 195 240 300 359
    python new_year.py celebration.mp4 --seed 2027

Preview frames are saved beside the MP4 as celebration_frame_XXX.png.
"""

import argparse
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Canvas and numerical utilities
# ---------------------------------------------------------------------------

W, H = 1920, 1080
FPS = 30
FRAMES = 12 * FPS
SHORE = 816
WATER_H = H - SHORE
F = np.float32
TAU = 2.0 * math.pi
FOG_SCALE = 8

FOG_X = (np.arange(W // FOG_SCALE, dtype=F)[None, :] + 0.5) * FOG_SCALE
FOG_Y = (np.arange(SHORE // FOG_SCALE, dtype=F)[:, None] + 0.5) * FOG_SCALE


def vec(x):
    return np.asarray(x, dtype=F)


def random_values(rng, count, low=0.0, high=1.0):
    return rng.uniform(low, high, size=count).astype(F)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def resize_like(image, reference):
    return cv2.resize(
        image,
        (reference.shape[1], reference.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )


# All internal color buffers use RGB floating-point radiance.
GOLD = vec((1.00, 0.445, 0.042))
HONEY = vec((1.00, 0.650, 0.147))
PEARL = vec((1.00, 0.765, 0.340))
CORAL = vec((1.00, 0.155, 0.046))
ROSE = vec((1.00, 0.040, 0.225))
PINK = vec((1.00, 0.105, 0.510))
VIOLET = vec((0.535, 0.100, 1.000))
BLUE = vec((0.075, 0.265, 1.000))
AQUA = vec((0.025, 0.775, 1.000))
MINT = vec((0.040, 1.000, 0.555))


# ---------------------------------------------------------------------------
# Vectorized subpixel particle rasterizer
# ---------------------------------------------------------------------------

def splat(dst, x, y, rgb, energy):
    """Add bilinearly distributed particle impulses, including collisions."""
    x, y = np.broadcast_arrays(vec(x), vec(y))

    if not x.size:
        return

    colors = vec(rgb) * vec(energy)[..., None]
    colors = np.broadcast_to(colors, x.shape + (3,)).reshape(-1, 3)

    x = x.ravel()
    y = y.ravel()

    height, width = dst.shape[:2]
    valid = (x >= 0.0) & (x < width - 1) & (y >= 0.0) & (y < height - 1)

    if not valid.all():
        if not valid.any():
            return
        x = x[valid]
        y = y[valid]
        colors = colors[valid]

    ix = x.astype(np.int32)
    iy = y.astype(np.int32)
    fx = x - ix.astype(F)
    fy = y - iy.astype(F)

    index = iy * width + ix
    pixels = dst.reshape(-1, 3)
    ax = 1.0 - fx
    ay = 1.0 - fy

    for offset, weight in (
        (0, ax * ay),
        (1, fx * ay),
        (width, ax * fy),
        (width + 1, fx * fy),
    ):
        np.add.at(pixels, index + offset, colors * weight[:, None])


def star_cross(dst, x, y, rgb, energy, reach=10.0):
    """Small, tapered diffraction accents on selected bright particles."""
    x = vec(x).reshape(-1, 1)
    if x.size == 0:
        return

    y = vec(y).reshape(-1, 1)
    rgb = vec(rgb).reshape(-1, 1, 3)
    energy = vec(energy).reshape(-1, 1)

    d = np.arange(-13, 14, dtype=F)[None, :]
    taper = np.maximum(0.0, 1.0 - np.abs(d) / reach) ** 2
    power = energy * taper

    splat(dst, x + d, y + 0.055 * d, rgb, power)
    splat(dst, x - 0.048 * d, y + 0.79 * d, rgb, power * 0.72)


def fog_disc(dst, x, y, radius, rgb, energy):
    if energy <= 0.00001:
        return

    distance = ((FOG_X - x) / radius) ** 2 + ((FOG_Y - y) / radius) ** 2
    profile = np.exp(-0.5 * distance)
    dst += profile[..., None] * vec(rgb) * energy


def luminous_field(impulses):
    """Antialiased particle cores and energy-preserving multiscale bloom."""
    core = cv2.GaussianBlur(impulses, (5, 5), 0.665)

    half = cv2.pyrDown(core)
    quarter = cv2.pyrDown(half)
    sixteenth = cv2.pyrDown(cv2.pyrDown(quarter))

    wide = blur(sixteenth, 1.95)
    medium = cv2.addWeighted(
        blur(quarter, 1.48), 0.235,
        resize_like(wide, quarter), 0.225,
        0.0,
    )
    near = cv2.addWeighted(
        blur(half, 1.04), 0.425,
        resize_like(medium, half), 1.0,
        0.0,
    )

    return cv2.add(core, resize_like(near, core))


# ---------------------------------------------------------------------------
# Procedural waterfront skyline
# ---------------------------------------------------------------------------

def build_city(rng):
    top = 432
    scale = 2
    height = SHORE - top
    canvas = np.zeros((height * scale, W * scale, 3), dtype=F)
    reflections = np.zeros((W, 3), dtype=F)
    positions = np.arange(W, dtype=F)

    def point(x, y):
        return int(round(x * scale)), int(round((y - top) * scale))

    def ink(color):
        return tuple(map(float, color))

    def box(x0, y0, x1, y1, color):
        cv2.rectangle(
            canvas, point(x0, y0), point(x1, y1), ink(color), -1
        )

    def line(x0, y0, x1, y1, color, width=1.0):
        cv2.line(
            canvas,
            point(x0, y0),
            point(x1, y1),
            ink(color),
            max(1, int(round(width * scale))),
        )

    def polygon(points, color):
        pts = np.asarray([point(x, y) for x, y in points], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], ink(color))

    def lamp(x, y, color, radius=1.0, reflection=0.0):
        cv2.circle(
            canvas,
            point(x, y),
            max(1, int(round(radius * scale))),
            ink(color),
            -1,
        )

        if reflection > 0.0:
            profile = np.exp(-0.5 * ((positions - x) / reflection) ** 2)
            reflections[:] += profile[:, None] * vec(color) * 0.0021

    def density(x):
        return (
            math.exp(-((x - 282.0) / 238.0) ** 2)
            + math.exp(-((x - 1617.0) / 248.0) ** 2)
        )

    windows = vec([
        (255, 158, 68),
        (255, 207, 128),
        (102, 185, 248),
        (154, 210, 226),
        (245, 177, 97),
    ])

    facades = vec([
        (26, 35, 57),
        (13, 22, 41),
        (7, 14, 29),
    ])

    def building(x, roof, width, layer, trim=None):
        base = facades[layer] * rng.uniform(0.83, 1.16)
        box(x, roof, x + width, SHORE, base)

        side = width * rng.uniform(0.15, 0.29)
        box(x + width - side, roof, x + width, SHORE, base * 0.67)
        line(x, roof, x + width, roof, base * 1.32, 0.55)

        if rng.random() < 0.49:
            a = x + width * 0.18
            box(a, roof - rng.uniform(3, 9), a + width * 0.41, roof, base)

        if layer == 1 and rng.random() < 0.25:
            antenna_x = x + width * rng.uniform(0.28, 0.75)
            antenna_y = roof - rng.uniform(9, 23)
            line(antenna_x, roof, antenna_x, antenna_y, base * 1.2, 0.65)
            lamp(antenna_x, antenna_y, (316, 43, 27), 0.65)

        sx = rng.uniform(3.4, 5.9) * (0.87, 1.0, 1.15)[layer]
        sy = rng.uniform(4.0, 6.4) * (0.88, 1.0, 1.08)[layer]
        main_color = windows[int(rng.integers(0, len(windows)))]
        strength = (0.49, 0.86, 0.72)[layer]
        window_width = sx * rng.uniform(0.22, 0.46)
        window_height = sy * rng.uniform(0.16, 0.32)

        for wy in np.arange(roof + 3.0, SHORE - 6, sy):
            if rng.random() < 0.28:
                continue

            row_color = main_color
            if rng.random() < 0.12:
                row_color = windows[int(rng.integers(0, len(windows)))]

            row_power = strength * rng.uniform(0.38, 1.04)
            chance = rng.uniform(0.23, 0.66)

            for wx in np.arange(x + 2.4, x + width - 2.0, sx):
                if rng.random() > chance:
                    continue

                exposure = row_power * rng.uniform(0.48, 1.22)
                if wx > x + width - side:
                    exposure *= 0.60

                box(
                    wx, wy,
                    wx + window_width, wy + window_height,
                    row_color * exposure,
                )

        if trim is not None:
            line(x + 1.3, roof + 2, x + 1.3, SHORE - 15, trim, 0.8)
            line(
                x + width - 2, roof + 2,
                x + width - 2, SHORE - 15,
                vec(trim) * 0.65, 0.65,
            )
            line(x + 1, roof + 1, x + width - 1, roof + 1, trim, 1.0)

    # Two overlapping depths of city blocks.
    for layer in (0, 1):
        x = -30.0

        while x < W:
            width = rng.uniform(13, 37) if layer == 0 else rng.uniform(23, 57)
            cluster = density(x + width * 0.5)

            if layer == 0:
                tower_height = rng.uniform(55, 106) + cluster * rng.uniform(45, 113)
            else:
                tower_height = rng.uniform(35, 83) + cluster * rng.uniform(37, 132)

            building(x, SHORE - tower_height, width, layer)
            x += width * rng.uniform(0.84, 1.01)

    # Distinct glass towers flanking the central view.
    for x, roof, width, color in (
        (66, 659, 48, (39, 110, 156)),
        (130, 622, 52, (128, 78, 39)),
        (306, 594, 55, (43, 117, 161)),
        (376, 640, 45, (102, 78, 132)),
        (1453, 623, 49, (58, 127, 173)),
        (1526, 582, 67, (37, 136, 155)),
        (1737, 632, 53, (110, 68, 126)),
        (1813, 658, 42, (41, 121, 163)),
    ):
        building(x, roof, width, 1, color)

    # Stepped Art Deco crown and illuminated spire.
    cx = 243
    building(205, 599, 76, 1, (104, 91, 65))

    for level in range(4):
        width = 64 - level * 12
        y = 599 - (level + 1) * 14
        left = cx - width * 0.5

        box(left, y, left + width, y + 14, (19, 29, 44))
        line(left, y, left + width, y, (226, 156, 74), 0.8)

        for xx in np.arange(left + 3, left + width - 1, 5):
            line(xx, y + 3, xx, y + 11, (151, 105, 56), 0.66)

    polygon([(230, 543), (243, 518), (256, 543)], (34, 40, 51))
    line(232, 542, 243, 518, (249, 166, 72), 1.0)
    line(254, 542, 243, 518, (200, 126, 56), 1.0)
    line(cx, 522, cx, 475, (70, 82, 99), 1.5)
    line(cx, 518, cx, 492, (290, 179, 67), 0.5)
    lamp(cx, 475, (454, 46, 24), 1.1)

    # Slender observation tower with a glowing viewing gallery.
    cx = 1680
    polygon(
        [(1658, SHORE), (1674, 559), (1686, 559), (1704, SHORE)],
        (13, 24, 42),
    )
    line(1668, SHORE, 1678, 560, (53, 107, 142), 1.4)
    line(1694, SHORE, 1684, 560, (32, 69, 100), 1.0)

    line(cx, 561, cx, 474, (62, 81, 103), 2.3)
    line(cx, 542, cx, 493, (97, 178, 199), 0.7)
    lamp(cx, 474, (420, 50, 29), 1.15)

    polygon(
        [(1648, 550), (1661, 542), (1699, 542), (1712, 550),
         (1702, 568), (1658, 568)],
        (21, 33, 52),
    )
    line(1648, 550, 1712, 550, (64, 210, 237), 1.25)
    line(1658, 566, 1702, 566, (161, 83, 225), 1.15)

    for xx in range(1654, 1709, 4):
        box(xx, 554, xx + 1.8, 559, (105, 164, 195))

    # Near bank.
    x = -12.0
    while x < W:
        width = rng.uniform(24, 66)
        height_near = rng.uniform(15, 42) + density(x) * rng.uniform(9, 42)
        building(x, SHORE - height_near, width, 2)
        x += width * rng.uniform(0.85, 1.0)

    # Suspension bridge, curved cables, stone piers and warm pin lights.
    def deck(x):
        return 781.0 + 9.0 * ((x - 960.0) / 520.0) ** 2

    def cable(x):
        d = abs(x - 960.0)

        if d <= 260.0:
            return 685.0 + 79.0 * (1.0 - (d / 260.0) ** 2)

        u = (d - 260.0) / 260.0
        return 685.0 + 105.0 * u * (1.72 - 0.72 * u)

    for x in range(440, 1480, 10):
        a = cable(x)
        b = cable(x + 10)

        line(x, a, x + 10, b, (86, 90, 104), 1.05)
        line(x, a + 2, x, deck(x), (39, 48, 66), 0.55)
        lamp(x, a, (346, 213, 89), 0.72)

    for x in (700, 1220):
        for side in (-1, 1):
            xx = x + side * 7
            box(xx - 3.5, 677, xx + 3.5, SHORE, (10, 21, 35))
            line(xx - 2, 680, xx - 2, 799, (137, 106, 68), 0.9)

        for yy in (684, 706, 741, 774):
            box(x - 10, yy, x + 10, yy + 3, (28, 40, 54))

        for yy in (709, 744):
            line(x - 6, yy, x + 6, yy + 26, (73, 77, 76), 0.8)
            line(x + 6, yy, x - 6, yy + 26, (73, 77, 76), 0.8)

        lamp(x - 7, 677, (422, 64, 38), 0.9)
        lamp(x + 7, 677, (422, 64, 38), 0.9)
        lamp(x, 789, (510, 284, 97), 1.6, 9.0)

    for x in range(440, 1480, 10):
        y0, y1 = deck(x), deck(x + 10)
        line(x, y0, x + 10, y1, (6, 14, 26), 7.2)
        line(x, y0 - 3.1, x + 10, y1 - 3.1, (120, 92, 60), 0.6)
        line(x, y0 + 2.5, x + 10, y1 + 2.5, (52, 67, 79), 0.6)

        if x % 20 == 0:
            lamp(x, y0 - 4, (310, 176, 72), 0.75)

    box(0, SHORE - 10, W, SHORE, (5, 12, 23))
    line(0, SHORE - 10, W, SHORE - 10, (38, 48, 60), 0.65)

    x = 8.0
    while x < W:
        color = (
            (510, 288, 99)
            if rng.random() < 0.67
            else (115, 312, 424)
        )

        line(x, SHORE - 9, x, SHORE - 16, (27, 34, 43), 0.6)
        lamp(
            x, SHORE - 16, color,
            rng.uniform(0.8, 1.38),
            rng.uniform(3.6, 9.5),
        )
        x += rng.uniform(24, 56)

    alpha = cv2.resize(
        (canvas[..., 0] > 0.0).astype(F),
        (W, height),
        interpolation=cv2.INTER_AREA,
    )

    city = cv2.resize(
        canvas, (W, height), interpolation=cv2.INTER_AREA
    ) * (1.0 / 255.0)

    hot = np.maximum(city - 0.145, 0.0)
    reduced = cv2.resize(
        hot, (W // 4, height // 4), interpolation=cv2.INTER_AREA
    )
    diffuse = resize_like(blur(reduced, 3.25), city)

    city += 0.49 * blur(hot, 1.25)
    city += 0.45 * blur(hot, 3.85)
    city += 0.74 * diffuse

    return top, city, alpha, reflections


def make_backdrop(rng):
    x = np.linspace(-1.0, 1.0, W, dtype=F)[None, :]
    y = np.arange(SHORE, dtype=F)[:, None]

    stops = [0, 190, 438, 627, 732, SHORE]
    palette = vec([
        (3.8, 7.0, 23.0),
        (6.0, 13.0, 35.0),
        (12.0, 24.0, 53.0),
        (28.0, 40.0, 73.0),
        (65.0, 60.0, 88.0),
        (107.0, 76.0, 84.0),
    ])

    ramp = vec(np.column_stack([
        np.interp(y[:, 0], stops, channel) for channel in palette.T
    ]))

    sky = ramp[:, None, :] * (1.0 - 0.155 * x * x)[..., None]

    # Multiscale, low-contrast atmospheric texture.
    vapor = np.zeros((SHORE // FOG_SCALE, W // FOG_SCALE), dtype=F)

    for nx, ny, amplitude in (
        (7, 5, 0.74),
        (17, 11, 0.43),
        (38, 25, 0.26),
        (89, 54, 0.15),
        (196, 95, 0.065),
    ):
        noise = rng.standard_normal((ny, nx)).astype(F)
        vapor += amplitude * cv2.resize(
            noise,
            (vapor.shape[1], vapor.shape[0]),
            interpolation=cv2.INTER_CUBIC,
        )

    clouds = cv2.resize(vapor, (W, SHORE), interpolation=cv2.INTER_CUBIC)
    sky *= np.clip(1.0 + 0.069 * clouds, 0.79, 1.21)[..., None]

    urban_haze = (
        np.exp(-((y - 708.0) / 157.0) ** 2)
        * (
            np.exp(-((x - 0.67) / 0.31) ** 2)
            + np.exp(-((x + 0.69) / 0.30) ** 2)
        )
    )
    sky += urban_haze[..., None] * vec((23.0, 11.0, 3.0))

    violet_haze = np.exp(
        -((x - 0.31) / 0.81) ** 2
        -((y - 321.0) / 289.0) ** 2
    )
    sky += violet_haze[..., None] * vec((3.3, 0.7, 6.6))

    sky += rng.normal(0, 0.48, (SHORE, W, 1)).astype(F)
    sky *= 1.0 / 255.0

    # Fine, distant stars.
    stars = np.zeros_like(sky)
    count = 1450
    sx = random_values(rng, count, 1, W - 2)
    sy = random_values(rng, count, 1, 655)
    heat = random_values(rng, count)

    star_colors = np.column_stack((
        0.60 + 0.39 * heat,
        0.75 + 0.18 * heat,
        1.00 - 0.23 * heat,
    )).astype(F)

    strength = (
        0.045 + 1.18 * random_values(rng, count) ** 5
    ) * (1.0 - 0.70 * sy / 655.0)

    splat(stars, sx, sy, star_colors, strength)
    sky += blur(stars, 0.61)
    sky += 0.33 * blur(stars, 1.70)

    visibility = np.ones((SHORE, W), dtype=F)

    # Misty ridges behind the city.
    for altitude, slope, color in (
        (691.0, 78.0, (24, 33, 56)),
        (737.0, 68.0, (15, 25, 44)),
    ):
        ridge = altitude - slope * np.abs(x[0]) ** 1.55

        for knots, amount in ((9, 17.0), (37, 7.0), (137, 2.5)):
            ridge += vec(np.interp(
                np.arange(W),
                np.linspace(0, W - 1, knots),
                rng.normal(0, amount, knots),
            ))

        cover = smooth((y - ridge[None, :]) / 1.8)
        sky *= (1.0 - 0.91 * cover)[..., None]
        sky += cover[..., None] * vec(color) / 255.0
        visibility *= 1.0 - 0.94 * cover

    top, city, alpha, shoreline_signal = build_city(rng)

    sky[top:] *= (1.0 - alpha)[..., None]
    sky[top:] += city
    visibility[top:] *= 1.0 - alpha

    air_texture = np.clip(1.0 + 0.205 * vapor, 0.53, 1.47).astype(F)

    return sky, visibility, shoreline_signal, air_texture


# ---------------------------------------------------------------------------
# Time-continuous, perspective-distorted water reflections
# ---------------------------------------------------------------------------

class Water:
    def __init__(self, rng, shoreline_signal):
        self.signal = shoreline_signal
        self.x = np.arange(W, dtype=F)[None, :]
        self.z = (np.arange(WATER_H, dtype=F)[:, None] + 0.5) / WATER_H

        self.source_y = (
            SHORE - 1.0 - (SHORE - 29.0) * self.z ** 1.32
        ).astype(F)

        self.base = (
            (1.0 - 0.66 * self.z)[..., None]
            * vec((5.3, 12.8, 25.3)) / 255.0
        )
        self.column_fade = np.exp(-4.35 * self.z)

        self.waves = []

        for nx, ny, omega in (
            (37, 65, 0.83),
            (91, 158, 1.39),
            (205, 317, 2.07),
        ):
            mx = np.broadcast_to(
                self.x * ((nx - 1.0) / (W - 1.0)),
                (WATER_H, W),
            ).copy().astype(F)

            my = np.broadcast_to(
                self.z * (1.52 - 0.52 * self.z) * (ny - 1.0),
                (WATER_H, W),
            ).copy().astype(F)

            pair = []

            for _ in range(2):
                noise = rng.standard_normal((ny, nx)).astype(F)

                pair.append(cv2.remap(
                    noise, mx, my,
                    cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT_101,
                ))

            self.waves.append((pair[0], pair[1], omega))

    def render(self, above, t):
        a, b, c = [
            cv2.addWeighted(
                first, math.cos(freq * t),
                second, math.sin(freq * t),
                0.0,
            )
            for first, second, freq in self.waves
        ]

        z = self.z

        dx = (
            (1.7 + 17.0 * z) * a
            + (1.1 + 15.5 * z) * b
            + (0.6 + 8.5 * z) * c
        )
        dy = (
            (3.0 + 28.0 * z) * a
            + (3.0 + 77.0 * z) * b
            + (1.5 + 62.0 * z) * c
        )

        small = cv2.resize(
            above,
            (W // 4, SHORE // 4),
            interpolation=cv2.INTER_AREA,
        )
        small = cv2.GaussianBlur(small, (3, 9), 0.70, sigmaY=1.68)

        mx = vec((self.x + dx + 0.5) * 0.25 - 0.5)
        my = vec((self.source_y + dy + 0.5) * 0.25 - 0.5)

        water = cv2.remap(
            small, mx, my,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        brightness = np.clip(
            0.48 + 0.103 * a + 0.167 * b + 0.255 * c,
            0.03, 1.36,
        )
        brightness *= 0.94 - 0.47 * z

        water *= brightness[..., None]
        water += self.base

        # Broken, elongated reflections of the individual waterfront lights.
        sample_x = np.clip(
            (self.x + dx * 0.89).astype(np.int32), 0, W - 1
        )
        ridges = np.maximum(0.0, 0.49 + 0.34 * c - 0.18 * b)
        glints = ridges * ridges * self.column_fade

        water += self.signal[sample_x] * glints[..., None]

        ripple = np.maximum(0.0, 0.21 * a + 0.39 * b + 0.45 * c)
        water += ripple[..., None] * vec((0.005, 0.012, 0.021))

        return cv2.GaussianBlur(water, (5, 1), 1.18)


# ---------------------------------------------------------------------------
# Choreography
#
# Each cue specifies:
# time, projected center x/y, radius, ascending-glint origin x, two colors.
# ---------------------------------------------------------------------------

GATHER_CUES = [
    (4.26, 960, 258, 225, 892, GOLD, HONEY),
    (4.59, 548, 363, 205, 714, HONEY, CORAL),
    (4.91, 1372, 361, 204, 1200, GOLD, PEARL),
]

CUES = [
    (0.78, 530, 291, 211, 737, AQUA, VIOLET),
    (1.12, 1381, 272, 214, 1175, ROSE, HONEY),
    (1.72, 953, 205, 171, 927, GOLD, CORAL),
    (2.07, 222, 364, 143, 106, VIOLET, PINK),
    (2.41, 1691, 369, 147, 1813, MINT, AQUA),
    (2.82, 715, 320, 225, 508, PINK, VIOLET),
    (3.13, 1205, 332, 207, 1370, BLUE, AQUA),
    (3.60, 350, 210, 155, 186, AQUA, MINT),
    (3.89, 1564, 208, 158, 1716, ROSE, CORAL),
] + GATHER_CUES + [
    (5.20, 177, 294, 142, 100, BLUE, AQUA),
    (5.47, 1740, 283, 143, 1825, VIOLET, ROSE),
    (5.81, 345, 150, 104, 150, ROSE, HONEY),
    (6.07, 1575, 151, 105, 1770, AQUA, MINT),
    (6.40, 172, 392, 108, 104, GOLD, CORAL),
    (6.64, 1747, 383, 111, 1812, HONEY, PINK),
    (7.22, 224, 228, 160, 115, VIOLET, AQUA),
    (7.50, 1691, 231, 162, 1805, MINT, BLUE),
    (8.25, 348, 139, 99, 147, ROSE, HONEY),
    (8.55, 1574, 148, 101, 1773, AQUA, VIOLET),
    (9.08, 161, 355, 123, 100, MINT, AQUA),
    (9.43, 1757, 351, 124, 1820, ROSE, CORAL),
    (10.04, 303, 198, 141, 130, PINK, VIOLET),
    (10.35, 1617, 203, 143, 1790, AQUA, MINT),
    (11.13, 165, 342, 123, 96, BLUE, HONEY),
    (11.36, 1755, 337, 125, 1824, VIOLET, ROSE),
]


# ---------------------------------------------------------------------------
# Analytic spherical digital particle bursts
# ---------------------------------------------------------------------------

class SphereBurst:
    def __init__(self, rng, cue):
        (
            self.time, self.cx, self.cy, self.radius,
            self.origin_x, outer, inner,
        ) = cue

        r = float(self.radius)
        cascading = 4.1 < self.time < 5.1

        self.duration = 1.13 + 0.0048 * r + (0.25 if cascading else 0.0)
        self.lead = 0.975 + 0.00065 * (SHORE - self.cy)
        self.gain = 0.68 + 0.32 * r / 225.0
        self.wake = 0.265 if cascading else 0.175
        self.wind = float(rng.uniform(-0.075, 0.075) * r)
        self.curvature = float(rng.uniform(-25.0, 25.0))

        self.atmosphere = 0.83 * outer + 0.17 * inner
        self.jet_color = 0.68 * PEARL + 0.32 * outer

        # Stable ascending-trail particles.
        count = 296
        self.launch_birth = random_values(rng, count)
        self.launch_vx = random_values(rng, count, -26, 26)
        self.launch_vy = random_values(rng, count, -10, 28)
        self.launch_power = random_values(rng, count, 0.7, 5.4)

        n = int(1.60 * r + 45)

        def sample(low=0.0, high=1.0):
            return random_values(rng, n, low, high)

        # Jittered Fibonacci distribution on a sphere, projected onto the sky.
        index = np.arange(n, dtype=F)
        z = (index + 0.5) * (2.0 / n) - 1.0
        angle = index * 2.39996323 + sample(-0.19, 0.19)
        inside = sample() < 0.235

        shell = sample(0.855, 1.065)
        shell[inside] *= sample(0.48, 0.72)[inside]

        projection = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        radial = r * projection * shell * (1.0 + 0.065 * z)

        self.dx = vec(radial * np.cos(angle))
        self.dy = vec(radial * np.sin(angle))

        self.drop = r * sample(0.33, 0.50)
        if cascading:
            self.drop *= 1.36

        mixture = sample(0.0, 0.105)
        mixture[inside] = sample(0.78, 1.0)[inside]

        self.color = vec(outer + (inner - outer) * mixture[:, None])
        self.tip_color = self.color * 0.925 + PEARL * 0.075

        self.phase = sample(0.0, TAU)
        self.death = sample(0.72, 1.065)
        self.head_power = sample(8.8, 17.8) * (1.0 + 0.22 * z) * self.gain
        self.trail_power = sample(1.17, 2.82) * self.gain
        self.trail_rate = sample(0.91, 1.62)
        self.special = sample() < 0.058

        # Detached, slower spark fragments sampled on the analytic trajectories.
        count = n * (10 if cascading else 6)
        parent = rng.integers(0, n, size=count)
        self.dust_birth = random_values(rng, count, 0.065, 0.81)
        self.dust_life = random_values(rng, count, 0.075, 0.255)

        birth = self.dust_birth
        expansion = 1.0 - np.exp(-4.05 * birth)

        self.dust_x = (
            self.cx + self.dx[parent] * expansion + self.wind * birth ** 2
        )
        self.dust_y = (
            self.cy + self.dy[parent] * expansion
            + self.drop[parent] * birth ** 2
        )

        self.dust_vx = (
            self.dx[parent] * 0.28 + random_values(rng, count, -38, 38)
        )
        self.dust_vy = (
            self.dy[parent] * 0.25
            + 1.7 * self.drop[parent] * birth
            + random_values(rng, count, -24, 41)
        )
        self.dust_color = (
            self.color[parent]
            * random_values(rng, count, 0.85, 4.15)[:, None]
        )

    def ascent_path(self, u):
        ease = u * (1.53 - 0.53 * u)

        x = (
            self.origin_x + (self.cx - self.origin_x) * u
            + self.curvature * np.sin(math.pi * u)
        )
        y = SHORE - 17.0 + (self.cy - SHORE + 17.0) * ease

        return x, y

    def positions(self, u):
        expansion = 1.0 - np.exp(-4.05 * u)
        x = self.cx + self.dx * expansion + self.wind * u * u
        y = self.cy + self.dy * expansion + self.drop * u * u
        return x, y

    def ascending_glint(self, dst, fog, age):
        q = 1.0 + age / self.lead

        if q <= 0.0:
            return

        gate = smooth(q * self.lead / 0.105) * smooth((0.15 - age) / 0.15)

        if gate > 0.0001:
            x, y = self.ascent_path(min(q, 1.0))

            splat(dst, x, y, self.jet_color, 28.0 * gate)
            star_cross(dst, x, y, self.jet_color, 4.75 * gate, 12.0)

            fog_disc(fog, x, y, 22.0, self.jet_color, 0.15 * gate)

        low = max(0.0, q - 0.19 / self.lead)
        high = min(1.0, q)

        if high > low:
            u = np.linspace(low, high, 105, dtype=F)
            x, y = self.ascent_path(u)

            taper = np.maximum(0.0, 1.0 - (q - u) * self.lead / 0.19)
            splat(dst, x, y, self.jet_color ** 1.30, 3.4 * taper ** 2)

        lag = (q - self.launch_birth) * self.lead
        active = (lag > 0.0) & (lag < 0.55)

        if active.any():
            dt = lag[active]
            x, y = self.ascent_path(self.launch_birth[active])

            x += self.launch_vx[active] * dt
            y += self.launch_vy[active] * dt + 97.0 * dt * dt

            energy = self.launch_power[active] * (1.0 - dt / 0.55) ** 2
            splat(dst, x, y, self.jet_color, energy)

    def draw(self, dst, fog, t):
        age = t - self.time

        if age <= -self.lead or age >= self.duration * 1.11:
            return

        if age < 0.56:
            self.ascending_glint(dst, fog, age)

        if age <= 0.0:
            return

        u = age / self.duration
        onset = smooth(u / 0.125)
        decay = smooth((self.death - u) / 0.365)

        # Slowly varying colored atmospheric scatter, never a white flash.
        haze_strength = (
            0.153 * self.gain
            * smooth(u / 0.115)
            * smooth((1.075 - u) / 0.86)
        )
        haze_radius = self.radius * (0.35 + 0.54 * (1.0 - math.exp(-3.3 * u)))

        fog_disc(
            fog,
            self.cx + self.wind * u * u,
            self.cy + self.radius * 0.19 * u * u,
            haze_radius,
            self.atmosphere,
            haze_strength,
        )

        if u < 1.065:
            # Adaptive trail integration: sample the recent trajectory densely
            # enough to remain smooth during the fastest expansion.
            low = max(0.0, u - self.wake)

            travel = self.radius * (
                math.exp(-4.05 * low) - math.exp(-4.05 * u)
                + 0.77 * (u * u - low * low)
            )

            segments = max(4, min(104, int(math.ceil(travel / 1.28))))
            samples = np.linspace(u, low, segments + 1, dtype=F)[:, None]

            px, py = self.positions(samples)
            mid = 0.5 * (samples[:-1] + samples[1:])

            ds = np.hypot(
                px[1:] - px[:-1],
                py[1:] - py[:-1],
            )

            taper = np.maximum(
                0.0,
                1.0 - ((u - mid) / self.wake) * self.trail_rate,
            ) ** 1.55

            variation = 0.91 + 0.09 * np.sin(self.phase + mid * 32.0)

            flux = (
                ds * taper * variation
                * self.trail_power * decay
                * smooth(mid / 0.12)
            )

            splat(
                dst,
                0.5 * (px[1:] + px[:-1]),
                0.5 * (py[1:] + py[:-1]),
                self.color,
                flux,
            )

            # Bright, independently shimmering particle heads.
            x, y = self.positions(u)

            shimmer = 0.94 + 0.15 * np.sin(self.phase + age * 6.25)
            energy = self.head_power * shimmer * decay * onset

            splat(dst, x, y, self.tip_color, energy)

            glint = (
                np.maximum(0.0, np.sin(self.phase + age * 3.65)) ** 7
                * decay * onset
            )
            selected = self.special & (glint > 0.055)

            if selected.any():
                star_cross(
                    dst,
                    x[selected], y[selected],
                    self.tip_color[selected],
                    3.45 * glint[selected],
                    8.5,
                )

        # Lingering individual spark fragments.
        lag = u - self.dust_birth
        active = (lag > 0.0) & (lag < self.dust_life)

        if active.any():
            dt = lag[active]
            fraction = dt / self.dust_life[active]

            x = self.dust_x[active] + self.dust_vx[active] * dt
            y = (
                self.dust_y[active]
                + self.dust_vy[active] * dt
                + 110.0 * dt * dt
            )

            fade = smooth(fraction / 0.18) * (1.0 - fraction) ** 1.6

            splat(dst, x, y, self.dust_color[active], fade)


# ---------------------------------------------------------------------------
# Temporary glyph geometry
#
# These silhouettes are used only to calculate particle target positions.
# No glyph bitmap, text image, or mask is composited into any video frame.
# ---------------------------------------------------------------------------

FALLBACK_GLYPHS = {
    "H": [
        (0, 0, 22, 0, 22, 40, 63, 40, 63, 0, 85, 0,
         85, 100, 63, 100, 63, 60, 22, 60, 22, 100, 0, 100),
    ],
    "A": [
        (0, 100, 36, 0, 62, 0, 99, 100, 75, 100,
         68, 79, 31, 79, 24, 100),
        (37, 60, 49, 22, 62, 60),
    ],
    "P": [
        (0, 0, 46, 0, 65, 5, 76, 19, 78, 35, 72, 50,
         57, 62, 42, 64, 22, 64, 22, 100, 0, 100),
        (22, 19, 43, 19, 53, 23, 56, 32, 52, 42, 43, 46, 22, 46),
    ],
    "Y": [
        (0, 0, 26, 0, 49, 38, 72, 0, 98, 0, 60, 60,
         60, 100, 38, 100, 38, 60),
    ],
    "N": [
        (0, 100, 0, 0, 22, 0, 65, 63, 65, 0, 87, 0,
         87, 100, 65, 100, 22, 37, 22, 100),
    ],
    "E": [
        (0, 0, 72, 0, 72, 19, 22, 19, 22, 40, 68, 40,
         68, 59, 22, 59, 22, 81, 74, 81, 74, 100, 0, 100),
    ],
    "W": [
        (0, 0, 23, 0, 38, 68, 55, 0, 77, 0, 94, 68,
         110, 0, 132, 0, 107, 100, 81, 100, 66, 39,
         50, 100, 24, 100),
    ],
    "R": [
        (0, 0, 46, 0, 65, 5, 76, 19, 78, 35, 72, 49,
         59, 59, 87, 100, 60, 100, 37, 63, 22, 63,
         22, 100, 0, 100),
        (22, 19, 43, 19, 53, 23, 56, 32, 52, 42, 43, 46, 22, 46),
    ],
}


def system_font():
    if os.name == "nt":
        directory = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        candidates = [
            str(directory / name)
            for name in (
                "arialbd.ttf",
                "segoeuib.ttf",
                "calibrib.ttf",
                "DejaVuSans-Bold.ttf",
                "arial.ttf",
            )
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        ]

    candidates += [
        "DejaVuSans-Bold.ttf",
        "Arial Bold.ttf",
        "LiberationSans-Bold.ttf",
        "arialbd.ttf",
        "Arial.ttf",
    ]

    for name in candidates:
        try:
            return ImageFont.truetype(name, 384)
        except (OSError, ValueError, ImportError):
            pass

    return None


def glyph_silhouette(character, face):
    if face is not None:
        image = Image.new("L", (640, 560), 0)
        drawing = ImageDraw.Draw(image)
        drawing.text((30, 8), character, font=face, fill=255)

        bounds = image.getbbox()
        if bounds is not None:
            return np.array(image.crop(bounds), dtype=np.uint8)

    # Completely self-contained vector fallback for the required capitals.
    mask = np.zeros((420, 552), dtype=np.uint8)

    for index, coordinates in enumerate(FALLBACK_GLYPHS[character]):
        polygon = np.asarray(coordinates, dtype=np.int32).reshape(-1, 2)
        polygon = polygon * 4 + 4
        cv2.fillPoly(mask, [polygon], 255 if index == 0 else 0)

    x, y, width, height = cv2.boundingRect(mask)
    return mask[y:y + height, x:x + width].copy()


def sample_glyph(mask, width, height, rng):
    """Jittered interior particles plus independently sampled outline grains."""
    scale = 2
    sw = int(round(width * scale))
    sh = int(height * scale)

    resized = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_CUBIC)
    binary = np.pad((resized >= 127).astype(np.uint8), 4)

    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    spacing = 4.26
    extent = int(math.ceil(math.hypot(width, height) * 0.66 / spacing)) + 3

    row, column = np.mgrid[-extent:extent + 1, -extent:extent + 1]

    gx = (
        column + 0.5 * (row % 2)
        + rng.uniform(-0.225, 0.225, column.shape)
    ) * spacing

    gy = (
        row + rng.uniform(-0.235, 0.235, row.shape)
    ) * spacing * 0.8660254

    angle = rng.uniform(0.08, 1.02)
    cosine = math.cos(angle)
    sine = math.sin(angle)

    xx = gx * cosine - gy * sine + width * 0.5
    yy = gx * sine + gy * cosine + height * 0.5

    ix = np.clip(
        np.rint(xx * scale + 3.5).astype(np.int32),
        0, binary.shape[1] - 1,
    )
    iy = np.clip(
        np.rint(yy * scale + 3.5).astype(np.int32),
        0, binary.shape[0] - 1,
    )

    inside = distance[iy, ix] >= 5.45

    interior = np.column_stack((
        xx[inside],
        yy[inside],
        np.zeros(np.count_nonzero(inside)),
    ))

    # Arc-length sampling keeps all boundaries and letter counters distinct.
    contours = cv2.findContours(
        binary.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )[-2]

    edge_groups = []

    for contour in contours:
        if len(contour) < 3:
            continue

        path = (contour[:, 0, :].astype(F) - 3.5) / scale
        path = np.vstack((path, path[:1]))

        lengths = np.hypot(
            np.diff(path[:, 0]),
            np.diff(path[:, 1]),
        )
        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))

        total = float(cumulative[-1])
        if total < 2.0:
            continue

        count = max(1, int(round(total / 3.52)))
        sample_distances = (
            np.arange(count) + 0.5 + rng.uniform(-0.14, 0.14, count)
        ) * (total / count)

        edge_x = np.interp(sample_distances, cumulative, path[:, 0])
        edge_y = np.interp(sample_distances, cumulative, path[:, 1])

        edge_x += rng.normal(0, 0.17, count)
        edge_y += rng.normal(0, 0.17, count)

        edge_groups.append(np.column_stack((
            edge_x, edge_y, np.ones(count)
        )))

    if edge_groups:
        return vec(np.vstack([interior] + edge_groups))

    return vec(interior)


# Completion by Neo after the persistent API returned a server_error.
# Preserve Astra's original canvas, skyline, water, burst and glyph primitives.
def title_targets(rng):
    face = system_font()
    letters = {c:glyph_silhouette(c,face) for c in sorted(set("HAPPYNEWYEAR"))}
    groups = []
    layout = (("HAPPY",964.0,177,165.0,24.0),("NEW YEAR",1268.0,154,397.0,19.0))
    for row,(text,line_width,cap_height,top,tracking) in enumerate(layout):
        characters=[]; gaps=[]
        for i,c in enumerate(text):
            if c==" ": continue
            characters.append(c)
            gaps.append(0.0 if i==0 else 92.0 if text[i-1]==" " else tracking)
        ratios=np.array([letters[c].shape[1]/letters[c].shape[0] for c in characters])
        natural=ratios*cap_height
        widths=natural*(line_width-sum(gaps))/natural.sum()
        cursor=(W-line_width)*0.5
        for i,(c,gap,width) in enumerate(zip(characters,gaps,widths)):
            cursor+=gap
            points=sample_glyph(letters[c],width,cap_height,rng)
            points[:,0]+=cursor; points[:,1]+=top
            groups.append(np.column_stack((points,np.full(len(points),row),np.full(len(points),i))))
            cursor+=width
    return vec(np.vstack(groups))

class LetterSparks:
    def __init__(self,rng):
        points=title_targets(rng)
        self.tx,self.ty,self.edge,self.row,self.letter=points.T
        n=len(points)
        self.phase=random_values(rng,n,0,TAU)
        self.birth=4.38+self.row*.55+self.letter*.105+random_values(rng,n,0,.34)
        self.arrive=7.0+self.row*.28+self.letter*.085+random_values(rng,n,0,.35)
        srcs=np.array([[960,258],[548,363],[1372,361]],dtype=F)
        nearest=np.argmin(np.abs(self.tx[:,None]-srcs[None,:,0])+np.abs(self.ty[:,None]-srcs[None,:,1])*.35,axis=1)
        self.sx=srcs[nearest,0]+random_values(rng,n,-32,32)
        self.sy=srcs[nearest,1]+random_values(rng,n,-22,22)
        self.bx=random_values(rng,n,-240,240)
        self.by=random_values(rng,n,-240,180)
        heat=random_values(rng,n)
        self.col=vec(GOLD+(PEARL-GOLD)*heat[:,None])
        self.power=random_values(rng,n,2.7,7.0)*(1+0.32*self.edge)
        self.glint=random_values(rng,n)<.008
        self.speed=random_values(rng,n,1.2,3.2)
    def draw(self,dst,fog,t):
        if t<4.38: return
        u=np.clip((t-self.birth)/(self.arrive-self.birth),0,1)
        a=smooth(u)
        wave=np.sin(np.pi*u)
        settle=smooth((t-self.arrive)/.6)
        active=(t>=self.birth)
        if not np.any(active): return
        driftx=np.sin(self.phase+t*self.speed)*(.32+.46*(1-self.edge))
        drifty=np.cos(self.phase+t*self.speed*.73)*(.28+.5*(1-self.edge))
        x=self.sx*(1-a)+self.tx*a+self.bx*wave+driftx*settle
        y=self.sy*(1-a)+self.ty*a+self.by*wave+drifty*settle
        fade=smooth((t-self.birth)/.2)
        twinkle=.82+.19*np.sin(self.phase+t*self.speed)+.26*np.maximum(0,np.sin(self.phase+t*3.8))**8
        intensity=self.power*fade*twinkle*(.64+.36*a)
        ids=active
        splat(dst,x[ids],y[ids],self.col[ids],intensity[ids])
        # Subtle short gold trails along the incoming particle path.
        for lag in (.05,.10,.16):
            q=np.clip((t-lag-self.birth)/(self.arrive-self.birth),0,1)
            qa=smooth(q); qw=np.sin(np.pi*q)
            mask=active&(t-lag>=self.birth)&(u<.995)
            if np.any(mask):
                sx=self.sx*(1-qa)+self.tx*qa+self.bx*qw
                sy=self.sy*(1-qa)+self.ty*qa+self.by*qw
                splat(dst,sx[mask],sy[mask],self.col[mask],intensity[mask]*(.20-lag*.63))
        bright=ids&self.glint&(u>.96)&(np.sin(self.phase+t*3)>0.75)
        if np.any(bright):
            star_cross(dst,x[bright],y[bright],self.col[bright],intensity[bright]*.4,8)
        fog_disc(fog,960,360,290,HONEY,.024*float(np.mean(a)))

class Animation:
    def __init__(self,seed):
        rng=np.random.default_rng(seed)
        self.sky,self.visibility,shore,self.texture=make_backdrop(rng)
        self.water=Water(rng,shore)
        self.bursts=[SphereBurst(rng,cue) for cue in CUES]
        self.letters=LetterSparks(rng)
        print("Letter particles:",len(self.letters.tx),flush=True)
    def frame(self,index):
        t=index/FPS
        dst=np.zeros((SHORE,W,3),dtype=F)
        fog=np.zeros((SHORE//FOG_SCALE,W//FOG_SCALE,3),dtype=F)
        for b in self.bursts: b.draw(dst,fog,t)
        self.letters.draw(dst,fog,t)
        glow=luminous_field(dst)
        fog=resize_like(fog*self.texture[...,None],self.sky)
        above=self.sky + (glow+fog)*self.visibility[...,None]
        below=self.water.render(above,t)
        image=np.vstack([above,below])
        # Filmic highlight roll-off on native linear-light RGB radiance.
        image=np.clip(1.0-np.exp(-np.maximum(image,0)*1.55),0,1)
        image=np.power(image,.87)
        return cv2.cvtColor((image*255+.5).astype(np.uint8),cv2.COLOR_RGB2BGR)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",type=int,default=2027)
    parser.add_argument("--preview",nargs="*",type=int)
    args=parser.parse_args()
    cv2.setNumThreads(4)
    anim=Animation(args.seed)
    if args.preview is not None:
        indices=args.preview or [0,60,135,195,240,300,359]
        for i in indices:
            assert 0<=i<FRAMES
            path=args.output.with_name(args.output.stem+f"_frame_{i:03d}.png")
            assert cv2.imwrite(str(path),anim.frame(i))
            print("Preview",i,flush=True)
        return
    writer=cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*"mp4v"),FPS,(W,H))
    if not writer.isOpened(): raise RuntimeError("MP4 writer could not open")
    try:
        for i in range(FRAMES):
            writer.write(anim.frame(i))
            if i%30==0: print(f"Rendered {i}/{FRAMES}",flush=True)
    finally:
        writer.release()
    print("Finished",args.output.name,flush=True)
if __name__=="__main__":
    main()
