"""Draw a generic 3D avatar using only three rotation angles."""

from math import cos, radians, sin, tau

import numpy as np


HEAD_RINGS = (
    (1.04, 0.02, 0.02, -0.07),
    (0.97, 0.32, 0.28, -0.07),
    (0.82, 0.48, 0.42, -0.07),
    (0.60, 0.56, 0.48, -0.06),
    (0.32, 0.59, 0.49, -0.05),
    (0.08, 0.57, 0.49, -0.05),
    (-0.17, 0.52, 0.46, -0.04),
    (-0.43, 0.47, 0.40, 0.00),
    (-0.68, 0.38, 0.32, 0.07),
    (-0.84, 0.25, 0.24, 0.14),
    (-0.91, 0.02, 0.02, 0.14),
)


def rings_geometry(rings, segments: int, x_shift: float = 0):
    vertices = [
        [(x_shift + rx * sin(tau * i / segments), y, z + rz * cos(tau * i / segments))
         for i in range(segments)]
        for y, rx, rz, z in rings
    ]
    return [
        (upper[i], lower[i], lower[(i + 1) % segments], upper[(i + 1) % segments])
        for upper, lower in zip(vertices, vertices[1:])
        for i in range(segments)
    ]


def panel(x0, x1, top, bottom, depth):
    def point(x, y):
        return x, y, depth - 0.69 * x * x
    return point(x0, top), point(x0, bottom), point(x1, bottom), point(x1, top)


class Avatar:
    def __init__(self):
        face = rings_geometry(HEAD_RINGS, 18)
        ears = [
            quad
            for x in (-0.55, 0.55)
            for quad in rings_geometry(
                ((0.29, 0.02, 0.03, -0.04), (0.19, 0.10, 0.13, -0.04),
                 (-0.10, 0.10, 0.12, -0.04), (-0.23, 0.02, 0.03, -0.04)),
                8, x,
            )
        ]
        neck = rings_geometry(((-0.57, 0.27, 0.25, -0.05), (-1.13, 0.25, 0.22, -0.06)), 12)
        visor_edges = (-0.43, -0.30, -0.15, 0.0, 0.15, 0.30, 0.43)
        visor = [panel(a, b, 0.35, 0.08, 0.455) for a, b in zip(visor_edges, visor_edges[1:])]
        eyes = [panel(-0.31, -0.15, 0.25, 0.18, 0.467), panel(0.15, 0.31, 0.25, 0.18, 0.467)]

        peak = (0, -0.12, 0.64)
        left, right = (-0.095, -0.19, 0.401), (0.095, -0.19, 0.401)
        bridge = (0, 0.18, 0.462)
        nose = [(bridge, left, peak, peak), (bridge, peak, right, right), (left, right, peak, peak)]
        mouth = [panel(-0.14, 0, -0.39, -0.43, 0.42), panel(0, 0.14, -0.39, -0.43, 0.42)]

        parts = [
            (neck, (57, 87, 124), 0), (ears, (70, 111, 145), 0), (face, (102, 160, 194), 0),
            (visor, (19, 39, 61), 1), (mouth, (33, 65, 92), 1),
            (eyes, (124, 245, 220), 2), (nose, (114, 170, 197), 2),
        ]
        self.vertices = np.float32([polygon for polygons, _, _ in parts for polygon in polygons])
        self.colors = np.float32([color for polygons, color, _ in parts for _ in polygons])
        self.layers = np.array([layer for polygons, _, layer in parts for _ in polygons])
        normals = np.cross(self.vertices[:, 1] - self.vertices[:, 0], self.vertices[:, 2] - self.vertices[:, 0])
        self.normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
        self.light = np.float32([-0.44, 0.66, 0.60])

    def draw(self, image_draw, yaw: float, pitch: float, roll: float) -> None:
        y, p, r = map(radians, (yaw, pitch, roll))
        cy, sy, cp, sp, cr, sr = cos(y), sin(y), cos(p), sin(p), cos(r), sin(r)
        turn = np.float32([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        nod = np.float32([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
        tilt = np.float32([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
        rotation = tilt @ turn @ nod
        view = self.vertices @ rotation.T
        normals = self.normals @ rotation.T
        visible = np.flatnonzero(normals[:, 2] > 0.005)
        depth = view[:, :, 2].mean(axis=1)
        light = 0.58 + 0.54 * np.clip(normals @ self.light, 0, 1)
        colors = np.clip(self.colors * light[:, None], 0, 255).astype(np.uint8)
        scale = 60 * 3.8 / (3.8 - view[:, :, 2])
        points = np.rint(np.stack((108 + view[:, :, 0] * scale, 79 - view[:, :, 1] * scale), axis=-1)).astype(int)
        for i in visible[np.lexsort((depth[visible], self.layers[visible]))]:
            image_draw.polygon([tuple(p) for p in points[i]], fill=tuple(colors[i]))
