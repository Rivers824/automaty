"""Interaktywna wizualizacja 3D zanurzania łodzi podwodnej (NumPy + Pillow RGBA + Tkinter)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from model import G, RHO, Submarine, U_MAX, U_MIN, required_ballast_volume

SEABED_DEPTH: float = 55.0
TANK_HX: float = 45.0
TANK_HY: float = 28.0


@dataclass
class Camera3D:
    """Kamera perspektywiczna sterowana myszą (obrót i przybliżenie)."""

    azimuth_deg: float = -64.0
    elevation_deg: float = 16.0
    distance: float = 122.0
    target_z: float = -27.5

    def vectors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        az = math.radians(self.azimuth_deg)
        el = math.radians(self.elevation_deg)
        target = np.array([0.0, 0.0, self.target_z], dtype=float)
        offset = self.distance * np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
            dtype=float,
        )
        cam_pos = target + offset
        forward = target - cam_pos
        forward /= np.linalg.norm(forward)
        world_up = np.array([0.0, 0.0, 1.0], dtype=float)
        right = np.cross(forward, world_up)
        norm_r = np.linalg.norm(right)
        if norm_r < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            right /= norm_r
        cam_up = np.cross(right, forward)
        return cam_pos, forward, right, cam_up

    def project(
        self, pts: np.ndarray, width: int, height: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rzutuje tablicę punktów (..., 3) na ekran (u, v, z_cam)."""
        cam_pos, forward, right, cam_up = self.vectors()
        rel = pts - cam_pos
        z_cam = rel @ forward
        x_cam = rel @ right
        y_cam = rel @ cam_up
        focal = 0.88 * float(height)
        safe_z = np.maximum(z_cam, 0.5)
        u = (width * 0.5) + focal * (x_cam / safe_z)
        v = (height * 0.5) - focal * (y_cam / safe_z)
        return u, v, z_cam


def _add_box_quads(
    quads: list[np.ndarray],
    colors: list[tuple[int, int, int]],
    kinds: list[str],
    cx: float,
    cy: float,
    cz: float,
    sx: float,
    sy: float,
    sz: float,
    color: tuple[int, int, int],
    kind: str = "body",
) -> None:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = cz - hz, cz + hz
    faces = [
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
        [(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x1, y0, z0), (x0, y0, z0), (x0, y0, z1), (x1, y0, z1)],
    ]
    for f in faces:
        quads.append(np.array(f, dtype=float))
        colors.append(color)
        kinds.append(kind)


def _hull_radius(x_norm: float) -> float:
    """Profil promienia kadłuba łodzi dla x_norm in [-1, 1]."""
    if x_norm >= 0.42:
        t = (x_norm - 0.42) / 0.58
        return max(0.06, math.sqrt(max(0.0, 1.0 - t * t)))
    if x_norm <= -0.35:
        t = (-0.35 - x_norm) / 0.65
        return max(0.10, 1.0 - 0.88 * (t ** 1.45))
    return 1.0


class SubmarineMesh:
    """Siatka 3D łodzi podwodnej ze wskaźnikiem balastu i śrubą napędową."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale
        self.length = 30.0 * scale
        self.radius = 3.2 * scale

        quads: list[np.ndarray] = []
        colors: list[tuple[int, int, int]] = []
        kinds: list[str] = []

        nx = 18
        nt = 12
        xs = np.linspace(-0.5 * self.length, 0.5 * self.length, nx + 1)
        thetas = np.linspace(0.0, 2.0 * math.pi, nt + 1)

        rings = []
        for x in xs:
            xn = x / (0.5 * self.length)
            r = self.radius * _hull_radius(xn)
            ring = np.column_stack(
                [np.full(nt + 1, x), r * np.cos(thetas), r * 0.92 * np.sin(thetas)]
            )
            rings.append((xn, ring))

        for i in range(nx):
            xn0, r0 = rings[i]
            _, r1 = rings[i + 1]
            in_ballast_x = -0.25 <= xn0 <= 0.25
            for j in range(nt):
                q = np.array([r0[j], r1[j], r1[j + 1], r0[j + 1]], dtype=float)
                mid_theta = 0.5 * (thetas[j] + thetas[j + 1])
                sin_t = math.sin(mid_theta)

                if in_ballast_x and abs(sin_t) < 0.28:
                    col = (40, 145, 200)
                    kind = "ballast"
                elif sin_t >= -0.05:
                    col = (74, 108, 142)
                    kind = "body"
                else:
                    col = (154, 52, 66)
                    kind = "body"

                quads.append(q)
                colors.append(col)
                kinds.append(kind)

        # Kiosk ze sterami głębokości i peryskopami
        _add_box_quads(
            quads, colors, kinds,
            cx=1.8 * scale, cy=0.0, cz=self.radius * 1.15,
            sx=5.4 * scale, sy=1.9 * scale, sz=3.3 * scale,
            color=(66, 98, 132), kind="body",
        )
        _add_box_quads(
            quads, colors, kinds,
            cx=2.4 * scale, cy=0.0, cz=self.radius * 1.35,
            sx=1.3 * scale, sy=6.2 * scale, sz=0.25 * scale,
            color=(86, 122, 158), kind="body",
        )
        _add_box_quads(
            quads, colors, kinds,
            cx=2.6 * scale, cy=0.0, cz=self.radius * 2.05,
            sx=0.28 * scale, sy=0.28 * scale, sz=2.2 * scale,
            color=(175, 195, 215), kind="body",
        )
        _add_box_quads(
            quads, colors, kinds,
            cx=1.3 * scale, cy=0.0, cz=self.radius * 1.92,
            sx=0.24 * scale, sy=0.24 * scale, sz=1.6 * scale,
            color=(150, 170, 195), kind="body",
        )

        # Usterzenie rufowe
        _add_box_quads(
            quads, colors, kinds,
            cx=-12.8 * scale, cy=0.0, cz=0.2 * scale,
            sx=2.8 * scale, sy=0.35 * scale, sz=5.4 * scale,
            color=(62, 92, 125), kind="body",
        )
        _add_box_quads(
            quads, colors, kinds,
            cx=-12.8 * scale, cy=0.0, cz=0.0,
            sx=2.6 * scale, sy=6.6 * scale, sz=0.35 * scale,
            color=(74, 108, 142), kind="body",
        )

        self.body_quads = np.array(quads, dtype=float)
        self.body_colors = colors
        self.body_kinds = kinds

        # 4-łopatowa śruba napędowa
        prop_q: list[np.ndarray] = []
        prop_c: list[tuple[int, int, int]] = []
        blade_len = 2.1 * scale
        blade_w = 0.65 * scale
        for k in range(4):
            ang = k * (math.pi / 2.0)
            ca, sa = math.cos(ang), math.sin(ang)
            py, pz = -sa, ca
            p0 = np.array([-15.3 * scale, 0.25 * blade_w * py, 0.25 * blade_w * pz])
            p1 = np.array([-15.3 * scale, blade_len * ca + 0.5 * blade_w * py, blade_len * sa + 0.5 * blade_w * pz])
            p2 = np.array([-15.5 * scale, blade_len * ca - 0.5 * blade_w * py, blade_len * sa - 0.5 * blade_w * pz])
            p3 = np.array([-15.5 * scale, -0.25 * blade_w * py, -0.25 * blade_w * pz])
            prop_q.append(np.array([p0, p1, p2, p3], dtype=float))
            prop_c.append((212, 175, 92))
        self.prop_quads = np.array(prop_q, dtype=float)
        self.prop_colors = prop_c

    def transform(
        self,
        z_center: float,
        pitch_deg: float,
        prop_angle: float,
        ballast_ratio: float,
    ) -> tuple[np.ndarray, list[tuple[int, int, int]], list[bool]]:
        """Zwraca przekształcone czworokąty łodzi, kolory bazowe i flagi dwustronności."""
        cp, sp = math.cos(prop_angle), math.sin(prop_angle)
        pq = self.prop_quads.copy()
        py = pq[:, :, 1] * cp - pq[:, :, 2] * sp
        pz = pq[:, :, 1] * sp + pq[:, :, 2] * cp
        pq[:, :, 1] = py
        pq[:, :, 2] = pz

        all_q = np.concatenate([self.body_quads, pq], axis=0)

        th = math.radians(pitch_deg)
        ct, st = math.cos(th), math.sin(th)
        qx = all_q[:, :, 0] * ct + all_q[:, :, 2] * st
        qz = -all_q[:, :, 0] * st + all_q[:, :, 2] * ct
        all_q[:, :, 0] = qx
        all_q[:, :, 2] = qz + z_center

        br = max(0.0, min(1.0, ballast_ratio))
        ballast_col = (
            int(30 + 36 * br),
            int(68 + 142 * br),
            int(105 + 145 * br),
        )
        out_colors = [
            ballast_col if k == "ballast" else c
            for c, k in zip(self.body_colors, self.body_kinds)
        ] + self.prop_colors
        two_sided = [False] * len(self.body_colors) + [True] * len(self.prop_colors)
        return all_q, out_colors, two_sided


def submarine_scale(sub: Submarine) -> float:
    """Dobiera proporcjonalną skalę 3D dla wybranej łodzi."""
    if sub.V_hull < 2000.0:
        return 0.80
    if sub.V_hull > 6000.0:
        return 1.24
    return 1.0


def _shade_color(
    base_rgb: tuple[int, int, int],
    normal: np.ndarray,
    light_dir: np.ndarray,
    depth_ratio: float,
) -> tuple[int, int, int]:
    diff = max(0.0, float(np.dot(normal, light_dir)))
    intensity = 0.42 + 0.62 * diff
    fog = 0.08 + 0.16 * max(0.0, min(1.0, depth_ratio))
    r = base_rgb[0] * intensity * (1.0 - fog) + 18.0 * fog
    g = base_rgb[1] * intensity * (1.0 - fog) + 65.0 * fog
    b = base_rgb[2] * intensity * (1.0 - fog) + 110.0 * fog
    return (
        int(max(0, min(255, r))),
        int(max(0, min(255, g))),
        int(max(0, min(255, b))),
    )


def _wall_strips(
    wall_id: str, n_strips: int = 12, is_front: bool = False
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Tworzy poziome pasy ściany akwarium z gradientem głębokości."""
    zs = np.linspace(0.0, -SEABED_DEPTH, n_strips + 1)
    quads = []
    cols = []
    for k in range(n_strips):
        z0, z1 = zs[k], zs[k + 1]
        t = (k + 0.5) / n_strips
        r = int(42 * (1.0 - t) + 12 * t)
        g = int(146 * (1.0 - t) + 48 * t)
        b = int(202 * (1.0 - t) + 92 * t)
        alpha = int(26 * (1.0 - t) + 46 * t) if is_front else int(118 * (1.0 - t) + 150 * t)
        if wall_id == "+x":
            q = [(TANK_HX, -TANK_HY, z0), (TANK_HX, TANK_HY, z0), (TANK_HX, TANK_HY, z1), (TANK_HX, -TANK_HY, z1)]
        elif wall_id == "-x":
            q = [(-TANK_HX, TANK_HY, z0), (-TANK_HX, -TANK_HY, z0), (-TANK_HX, -TANK_HY, z1), (-TANK_HX, TANK_HY, z1)]
        elif wall_id == "+y":
            q = [(TANK_HX, TANK_HY, z0), (-TANK_HX, TANK_HY, z0), (-TANK_HX, TANK_HY, z1), (TANK_HX, TANK_HY, z1)]
        else:
            q = [(-TANK_HX, -TANK_HY, z0), (TANK_HX, -TANK_HY, z0), (TANK_HX, -TANK_HY, z1), (-TANK_HX, -TANK_HY, z1)]
        quads.append(q)
        cols.append((r, g, b, alpha))
    return np.array(quads, dtype=float), cols


_WALL_DEFS = [
    ("+x", np.array([1.0, 0.0, 0.0]), np.array([TANK_HX, 0.0, -27.5])),
    ("-x", np.array([-1.0, 0.0, 0.0]), np.array([-TANK_HX, 0.0, -27.5])),
    ("+y", np.array([0.0, 1.0, 0.0]), np.array([0.0, TANK_HY, -27.5])),
    ("-y", np.array([0.0, -1.0, 0.0]), np.array([0.0, -TANK_HY, -27.5])),
]
_BACK_WALL_CACHE = {wid: _wall_strips(wid, 12, is_front=False) for wid, _, _ in _WALL_DEFS}
_FRONT_WALL_CACHE = {wid: _wall_strips(wid, 12, is_front=True) for wid, _, _ in _WALL_DEFS}


def _seabed_tiles(nx: int = 10, ny: int = 6) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    xs = np.linspace(-TANK_HX, TANK_HX, nx + 1)
    ys = np.linspace(-TANK_HY, TANK_HY, ny + 1)
    quads = []
    cols = []
    for i in range(nx):
        for j in range(ny):
            quads.append([
                (xs[i], ys[j], -SEABED_DEPTH),
                (xs[i + 1], ys[j], -SEABED_DEPTH),
                (xs[i + 1], ys[j + 1], -SEABED_DEPTH),
                (xs[i], ys[j + 1], -SEABED_DEPTH),
            ])
            variation = ((i * 7 + j * 13) % 5 - 2) * 5
            cols.append((94 + variation, 98 + variation, 74 + variation, 245))
    return np.array(quads, dtype=float), cols


_SEABED_QUADS, _SEABED_COLS = _seabed_tiles()


def _surface_waves(anim_t: float, nx: int = 10, ny: int = 6) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    xs = np.linspace(-TANK_HX, TANK_HX, nx + 1)
    ys = np.linspace(-TANK_HY, TANK_HY, ny + 1)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    zg = 0.35 * np.sin(0.18 * xg + 1.8 * anim_t) + 0.22 * np.cos(0.24 * yg - 1.3 * anim_t)

    quads = []
    cols = []
    for i in range(nx):
        for j in range(ny):
            z_avg = 0.25 * (zg[i, j] + zg[i + 1, j] + zg[i + 1, j + 1] + zg[i, j + 1])
            quads.append([
                (xs[i], ys[j], zg[i, j]),
                (xs[i + 1], ys[j], zg[i + 1, j]),
                (xs[i + 1], ys[j + 1], zg[i + 1, j + 1]),
                (xs[i], ys[j + 1], zg[i, j + 1]),
            ])
            crest = max(-1.0, min(1.0, z_avg / 0.55))
            r = int(68 + 38 * crest)
            g = int(172 + 40 * crest)
            b = int(218 + 25 * crest)
            cols.append((r, g, b, 118))
    return np.array(quads, dtype=float), cols


def render_3d_frame(
    width: int,
    height: int,
    camera: Camera3D,
    mesh: SubmarineMesh,
    depth: float,
    velocity: float,
    ballast_ratio: float,
    anim_t: float,
) -> Image.Image:
    """Renderuje pojedynczą klatkę 3D sceny podwodnej."""
    width = max(320, int(width))
    height = max(220, int(height))
    img = Image.new("RGB", (width, height), (8, 17, 32))
    draw = ImageDraw.Draw(img, "RGBA")

    cam_pos, _, _, _ = camera.vectors()
    light_dir = np.array([0.35, -0.35, 0.87], dtype=float)
    light_dir /= np.linalg.norm(light_dir)

    back_walls = []
    front_walls = []
    for wid, normal, center in _WALL_DEFS:
        if float(np.dot(normal, cam_pos - center)) < 0.0:
            back_walls.append(wid)
        else:
            front_walls.append(wid)

    # 1. Tylne ściany akwarium
    for wid in back_walls:
        wq, wc = _BACK_WALL_CACHE[wid]
        u, v, zc = camera.project(wq, width, height)
        order = np.argsort(-zc.mean(axis=1))
        for idx in order:
            if np.min(zc[idx]) <= 0.6:
                continue
            pts = [(float(u[idx, k]), float(v[idx, k])) for k in range(4)]
            draw.polygon(pts, fill=wc[idx])

    # 2. Dno morskie + miękki cień łodzi na dnie
    su, sv, szc = camera.project(_SEABED_QUADS, width, height)
    for idx in range(len(_SEABED_QUADS)):
        if np.min(szc[idx]) <= 0.6:
            continue
        pts = [(float(su[idx, k]), float(sv[idx, k])) for k in range(4)]
        draw.polygon(pts, fill=_SEABED_COLS[idx], outline=(76, 80, 62, 110))

    keel_clearance = max(0.0, SEABED_DEPTH - depth)
    shadow_factor = max(0.18, 1.0 - keel_clearance / 70.0)
    sh_rx = mesh.length * (0.50 + 0.16 * (1.0 - shadow_factor))
    sh_ry = mesh.radius * (1.15 + 0.45 * (1.0 - shadow_factor))
    thetas = np.linspace(0.0, 2.0 * math.pi, 20, endpoint=False)
    for ring_scale, alpha_base in ((1.22, 42), (0.85, 78)):
        sh_pts = np.column_stack([
            sh_rx * ring_scale * np.cos(thetas),
            sh_ry * ring_scale * np.sin(thetas),
            np.full(len(thetas), -SEABED_DEPTH + 0.05),
        ])
        pu, pv, pzc = camera.project(sh_pts, width, height)
        if np.min(pzc) > 0.6:
            poly = [(float(pu[k]), float(pv[k])) for k in range(len(thetas))]
            draw.polygon(poly, fill=(10, 14, 18, int(alpha_base * shadow_factor)))

    # 3. Łódź podwodna 3D
    depth_clamped = max(0.0, min(SEABED_DEPTH, depth))
    z_top = -2.4 * mesh.scale
    z_bot = -SEABED_DEPTH + 3.1 * mesh.scale
    z_center = z_top + (depth_clamped / SEABED_DEPTH) * (z_bot - z_top)

    pitch_deg = min(6.5, 2.2 * abs(velocity))
    if keel_clearance < 3.0:
        pitch_deg *= keel_clearance / 3.0
    prop_angle = anim_t * (5.5 if keel_clearance > 0.2 else 0.8)

    hull_quads, hull_cols, two_sided = mesh.transform(
        z_center=z_center,
        pitch_deg=pitch_deg,
        prop_angle=prop_angle,
        ballast_ratio=ballast_ratio,
    )
    hu, hv, hzc = camera.project(hull_quads, width, height)

    v1 = hull_quads[:, 1] - hull_quads[:, 0]
    v2 = hull_quads[:, 2] - hull_quads[:, 0]
    normals = np.cross(v1, v2)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(n_len, 1e-8)
    centers = hull_quads.mean(axis=1)

    order = np.argsort(-hzc.mean(axis=1))
    depth_ratio = depth_clamped / SEABED_DEPTH
    for idx in order:
        if np.min(hzc[idx]) <= 0.6:
            continue
        to_cam = cam_pos - centers[idx]
        if not two_sided[idx] and float(np.dot(normals[idx], to_cam)) <= 0.0:
            continue
        n_vec = normals[idx]
        if two_sided[idx] and float(np.dot(n_vec, to_cam)) < 0.0:
            n_vec = -n_vec
        shaded = _shade_color(hull_cols[idx], n_vec, light_dir, depth_ratio)
        pts = [(float(hu[idx, k]), float(hv[idx, k])) for k in range(4)]
        draw.polygon(pts, fill=shaded + (255,))

    # 4. Bąbelki powietrza ze zbiorników balastowych przy zanurzaniu
    if depth_clamped > 0.5 and keel_clearance > 0.3 and ballast_ratio > 0.02:
        b_pts = []
        for b in range(18):
            phase = (anim_t * 0.55 + b * 0.17) % 1.0
            bx = math.sin(b * 2.3) * (4.5 * mesh.scale)
            by = math.cos(b * 1.9) * (1.8 * mesh.scale)
            bz = z_center + (0.0 - z_center) * phase
            if bz < -0.4:
                b_pts.append((bx, by, bz))
        if b_pts:
            b_arr = np.array(b_pts, dtype=float)
            bu, bv, bzc = camera.project(b_arr, width, height)
            for k in range(len(b_arr)):
                if bzc[k] <= 1.0:
                    continue
                rad = max(1.5, min(4.0, 260.0 / float(bzc[k])))
                draw.ellipse(
                    (float(bu[k]) - rad, float(bv[k]) - rad, float(bu[k]) + rad, float(bv[k]) + rad),
                    fill=(186, 230, 253, 130),
                )

    # 5. Falująca powierzchnia wody
    surf_q, surf_c = _surface_waves(anim_t)
    sfu, sfv, sfzc = camera.project(surf_q, width, height)
    for idx in np.argsort(-sfzc.mean(axis=1)):
        if np.min(sfzc[idx]) <= 0.6:
            continue
        pts = [(float(sfu[idx, k]), float(sfv[idx, k])) for k in range(4)]
        draw.polygon(pts, fill=surf_c[idx], outline=(165, 228, 255, 75))

    # 6. Przednie półprzezroczyste ściany akwarium
    front_items: list[tuple[float, list[tuple[float, float]], tuple[int, int, int, int]]] = []
    for wid in front_walls:
        wq, wc = _FRONT_WALL_CACHE[wid]
        u, v, zc = camera.project(wq, width, height)
        for idx in range(len(wq)):
            if np.min(zc[idx]) <= 0.6:
                continue
            pts = [(float(u[idx, k]), float(v[idx, k])) for k in range(4)]
            front_items.append((float(zc[idx].mean()), pts, wc[idx]))
    front_items.sort(key=lambda item: -item[0])
    for _, pts, col in front_items:
        draw.polygon(pts, fill=col)

    top_corners = np.array([
        [-TANK_HX, -TANK_HY, 0.0],
        [TANK_HX, -TANK_HY, 0.0],
        [TANK_HX, TANK_HY, 0.0],
        [-TANK_HX, TANK_HY, 0.0],
    ], dtype=float)
    cu, cv, czc = camera.project(top_corners, width, height)
    if np.min(czc) > 0.6:
        for k in range(4):
            nk = (k + 1) % 4
            draw.line(
                [(float(cu[k]), float(cv[k])), (float(cu[nk]), float(cv[nk]))],
                fill=(147, 215, 250, 155),
                width=2,
            )

    return img


class Submarine3DWindow(tk.Toplevel):
    """Czyste inżynierskie okno 3D prezentujące zanurzanie łodzi podwodnej."""

    def __init__(
        self,
        parent: tk.Misc,
        sub: Submarine,
        v_ref: float,
        kp: float,
        Ti: float,
        h0: float,
        Tp: float,
    ) -> None:
        super().__init__(parent)
        self.title("Zanurzanie łodzi podwodnej — wizualizacja 3D")
        self.geometry("1160x740")
        self.minsize(900, 580)
        self.configure(bg="#081120")

        self.sub = sub
        self.kp = kp
        self.Ti = Ti
        self.h0 = h0
        self.Tp = max(0.05, Tp)
        self.mesh = SubmarineMesh(scale=submarine_scale(sub))
        self.camera = Camera3D()

        self.var_v_ref = tk.DoubleVar(value=max(0.2, min(3.0, v_ref)))
        self.var_v_lbl = tk.StringVar(value=f"{self.var_v_ref.get():.1f}")
        self.var_speed_mult = tk.DoubleVar(value=2.0)

        self.paused = False
        self._after_id: str | None = None
        self._drag_last: tuple[int, int] | None = None
        self._photo: ImageTk.PhotoImage | None = None

        self._build_ui()
        self.reset_simulation()
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self._schedule_next_frame()

    def _build_ui(self) -> None:
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=0)
        self.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            self,
            bg="#081120",
            highlightthickness=0,
            borderwidth=0,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")

        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", lambda _e: setattr(self, "_drag_last", None))
        self.canvas.bind("<MouseWheel>", self._on_mouse_wheel)

        self._img_item = self.canvas.create_image(0, 0, anchor="nw")
        self._hud_status = self.canvas.create_text(
            18, 16, anchor="nw", text="", fill="#38bdf8", font=("Segoe UI", 14, "bold")
        )
        self._hud_info = self.canvas.create_text(
            18, 44, anchor="nw", text="", fill="#cbd5e1", font=("Segoe UI", 10)
        )
        self._hud_hint = self.canvas.create_text(
            1140,
            18,
            anchor="ne",
            text="Przeciągnij myszą: obrót   •   Kółko: zoom",
            fill="#94a3b8",
            font=("Segoe UI", 9),
        )
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        btn_cam = tk.Button(
            self,
            text="Reset widoku",
            bg="#132238",
            fg="#cbd5e1",
            activebackground="#1e3556",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 8),
            padx=8,
            pady=3,
            cursor="hand2",
            command=self._reset_camera,
        )
        btn_cam.place(relx=1.0, x=-16, y=40, anchor="ne")

        bar = tk.Frame(
            self,
            bg="#0d1729",
            highlightthickness=1,
            highlightbackground="#1f2d45",
            padx=16,
            pady=10,
        )
        bar.grid(row=1, column=0, sticky="ew")
        bar.columnconfigure(1, weight=1)

        tk.Label(
            bar,
            text="Prędkość zanurzania [m/s]",
            bg="#0d1729",
            fg="#cbd5e1",
            font=("Segoe UI", 9),
        ).grid(row=0, column=0, sticky="w", padx=(0, 12))

        slider_frame = tk.Frame(bar, bg="#0d1729")
        slider_frame.grid(row=0, column=1, sticky="ew", padx=(0, 16))
        slider_frame.columnconfigure(0, weight=1)

        tk.Label(
            slider_frame,
            textvariable=self.var_v_lbl,
            bg="#0d1729",
            fg="#f1f5f9",
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0)

        self.scale_v = tk.Scale(
            slider_frame,
            variable=self.var_v_ref,
            from_=0.2,
            to=3.0,
            resolution=0.1,
            orient="horizontal",
            showvalue=False,
            bg="#0d1729",
            troughcolor="#1e293b",
            activebackground="#38bdf8",
            highlightthickness=0,
            bd=0,
            sliderrelief="flat",
            command=lambda _v: self.var_v_lbl.set(f"{self.var_v_ref.get():.1f}"),
        )
        self.scale_v.grid(row=1, column=0, sticky="ew")

        speed_box = tk.Frame(bar, bg="#0d1729")
        speed_box.grid(row=0, column=2, padx=(0, 12))
        tk.Label(
            speed_box, text="Tempo:", bg="#0d1729", fg="#94a3b8", font=("Segoe UI", 9)
        ).pack(side="left", padx=(0, 6))
        for mult in (1.0, 2.0, 4.0):
            ttk.Radiobutton(
                speed_box,
                text=f"{int(mult)}×",
                variable=self.var_speed_mult,
                value=mult,
            ).pack(side="left", padx=2)

        self.btn_pause = tk.Button(
            bar,
            text="Pauza",
            bg="#1e293b",
            fg="#f1f5f9",
            activebackground="#334155",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
            command=self._toggle_pause,
        )
        self.btn_pause.grid(row=0, column=3, padx=(0, 8))

        self.btn_reset = tk.Button(
            bar,
            text="Od nowa",
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=18,
            pady=6,
            cursor="hand2",
            command=self.reset_simulation,
        )
        self.btn_reset.grid(row=0, column=4)

    def update_parameters(
        self, sub: Submarine, v_ref: float, kp: float, Ti: float, h0: float, Tp: float
    ) -> None:
        """Aktualizuje parametry wybrane w głównym oknie i restartuje wizualizację 3D."""
        self.sub = sub
        self.kp = kp
        self.Ti = Ti
        self.h0 = h0
        self.Tp = max(0.05, Tp)
        self.mesh = SubmarineMesh(scale=submarine_scale(sub))
        self.var_v_ref.set(max(0.2, min(3.0, v_ref)))
        self.var_v_lbl.set(f"{self.var_v_ref.get():.1f}")
        self.reset_simulation()

    def reset_simulation(self) -> None:
        """Ustawia łódź na powierzchni i resetuje stan pętli PI."""
        self.sim_time = 0.0
        self.anim_t = 0.0
        self.depth = 0.0
        self.velocity = 0.0
        self.h_tank = max(0.0, min(self.sub.h_max, self.h0))
        self.e_sum = 0.0
        self._accum_dt = 0.0
        self.paused = False
        if hasattr(self, "btn_pause"):
            self.btn_pause.configure(text="Pauza")
        self._draw_current_frame()

    def _step_physics(self, dt_real: float) -> None:
        """Wykonuje kroki symulacji zgodnie z równaniami z model.py."""
        if self.paused:
            return
        dt_sim = dt_real * float(self.var_speed_mult.get())
        self.anim_t += dt_real

        if self.depth >= SEABED_DEPTH:
            self.velocity = 0.0
            return

        self._accum_dt += dt_sim
        v_ref = float(self.var_v_ref.get())
        vb_target = required_ballast_volume(self.sub, v_ref)

        while self._accum_dt >= self.Tp and self.depth < SEABED_DEPTH:
            self._accum_dt -= self.Tp
            self.sim_time += self.Tp

            vb = self.sub.A * self.h_tank
            e = vb_target - vb
            u_obl = self.kp * (e + (self.Tp / self.Ti) * (self.e_sum + e))
            u_sat = float(np.clip(u_obl, U_MIN, U_MAX))
            if not ((u_obl > U_MAX and e > 0.0) or (u_obl < U_MIN and e < 0.0)):
                self.e_sum += e

            if u_sat >= 0.0:
                qd = (self.sub.Qd_max / 10.0) * u_sat
                qo = 0.0
            else:
                qd = 0.0
                qo = (self.sub.Qd_max / 10.0) * (-u_sat)

            self.h_tank = float(
                np.clip(self.h_tank + ((qd - qo) / self.sub.A) * self.Tp, 0.0, self.sub.h_max)
            )
            m = self.sub.m0 + RHO * vb
            fg = m * G
            fop = 0.5 * RHO * self.sub.Cd * self.sub.S * self.velocity * abs(self.velocity)
            fnet = fg - self.sub.Fw - fop
            self.velocity = max(0.0, self.velocity + (fnet / m) * self.Tp)
            self.depth = min(SEABED_DEPTH, self.depth + self.velocity * self.Tp)
            if self.depth >= SEABED_DEPTH:
                self.velocity = 0.0
                break

    def _draw_current_frame(self) -> None:
        w = max(self.canvas.winfo_width(), 900)
        h = max(self.canvas.winfo_height(), 500)
        vb = self.sub.A * self.h_tank
        ballast_ratio = vb / self.sub.Vb_max if self.sub.Vb_max > 0 else 0.0

        pil_img = render_3d_frame(
            width=w,
            height=h,
            camera=self.camera,
            mesh=self.mesh,
            depth=self.depth,
            velocity=self.velocity,
            ballast_ratio=ballast_ratio,
            anim_t=self.anim_t,
        )
        self._photo = ImageTk.PhotoImage(pil_img)
        self.canvas.itemconfigure(self._img_item, image=self._photo)

        to_bottom = max(0.0, SEABED_DEPTH - self.depth)
        v_ref = float(self.var_v_ref.get())
        if to_bottom <= 0.05:
            status_txt = "Łódź osiadła na dnie"
            status_col = "#f59e0b"
        elif abs(self.velocity - v_ref) <= 0.05:
            status_txt = "Prędkość zanurzania ustalona"
            status_col = "#34d399"
        else:
            status_txt = "Napełnianie balastów i zanurzanie..."
            status_col = "#38bdf8"

        self.canvas.itemconfigure(self._hud_status, text=status_txt, fill=status_col)
        self.canvas.itemconfigure(
            self._hud_info,
            text=(
                f"Zanurzenie: {self.depth:.1f} m   |   Do dna: {to_bottom:.1f} m\n"
                f"Prędkość: {self.velocity:.2f} m/s (cel: {v_ref:.1f} m/s)\n"
                f"Woda w balastach: {vb:.1f} / {self.sub.Vb_max:.0f} m³   |   Czas: {self.sim_time:.1f} s"
            ),
        )
        self.canvas.tag_raise(self._hud_status)
        self.canvas.tag_raise(self._hud_info)
        self.canvas.tag_raise(self._hud_hint)

    def _schedule_next_frame(self) -> None:
        self._after_id = self.after(33, self._tick)

    def _tick(self) -> None:
        if not self.winfo_exists():
            return
        self._step_physics(0.033)
        self._draw_current_frame()
        self._schedule_next_frame()

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        self.btn_pause.configure(text="Wznów" if self.paused else "Pauza")

    def _reset_camera(self) -> None:
        self.camera = Camera3D()
        self._draw_current_frame()

    def _on_canvas_resize(self, event: tk.Event) -> None:
        self.canvas.coords(self._hud_hint, event.width - 16, 18)

    def _on_mouse_down(self, event: tk.Event) -> None:
        self._drag_last = (event.x, event.y)

    def _on_mouse_drag(self, event: tk.Event) -> None:
        if self._drag_last is None:
            return
        dx = event.x - self._drag_last[0]
        dy = event.y - self._drag_last[1]
        self._drag_last = (event.x, event.y)
        self.camera.azimuth_deg = (self.camera.azimuth_deg - dx * 0.45) % 360.0
        self.camera.elevation_deg = max(-5.0, min(75.0, self.camera.elevation_deg + dy * 0.35))
        if self.paused:
            self._draw_current_frame()

    def _on_mouse_wheel(self, event: tk.Event) -> None:
        delta = -1.0 if event.delta > 0 else 1.0
        self.camera.distance = max(68.0, min(230.0, self.camera.distance + delta * 8.0))
        if self.paused:
            self._draw_current_frame()

    def destroy(self) -> None:
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        super().destroy()
