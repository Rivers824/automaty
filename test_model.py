"""Testy jednostkowe modelu zbiornika balastowego, wykresów oraz wizualizacji 3D."""

from __future__ import annotations

import re
import unittest

import numpy as np
from matplotlib.figure import Figure

from app import plot_results
from model import SUBMARINES, U_MAX, U_MIN, required_ballast_volume, simulate
from sim3d import Camera3D, SEABED_DEPTH, SubmarineMesh, render_3d_frame, submarine_scale


def _strip_unit_brackets(text: str) -> str:
    """Usuwa nawiasy z jednostkami SI (np. [kN], [m/s]) przed sprawdzeniem wielkości liter."""
    return re.sub(r"\[[^\]]*\]", "", text)


class TestBallastTankModel(unittest.TestCase):
    def test_default_submarine_matches_schema_dimensions(self) -> None:
        self.assertEqual(len(SUBMARINES), 3)
        default_sub = SUBMARINES[1]
        self.assertAlmostEqual(default_sub.A, 200.0)
        self.assertAlmostEqual(default_sub.h_max, 4.0)
        self.assertAlmostEqual(default_sub.Vb_max, 800.0)
        self.assertAlmostEqual(default_sub.Qd_max, 10.0)
        self.assertAlmostEqual(default_sub.V_hull, 4000.0)

    def test_pi_loop_converges_for_filling_and_emptying(self) -> None:
        for sub in SUBMARINES:
            for v_ref, h0 in ((1.0, 0.0), (2.0, 0.0), (2.8, 0.0), (1.0, sub.h_max)):
                with self.subTest(sub=sub.name, v_ref=v_ref, h0=h0):
                    res = simulate(
                        sub,
                        v_ref=v_ref,
                        kp=sub.default_kp,
                        Ti=sub.default_Ti,
                        h0=h0,
                        Tp=0.5,
                        Tsim=180.0,
                    )
                    expected_vb = required_ballast_volume(sub, v_ref)
                    self.assertAlmostEqual(res.Vb_target, expected_vb, places=6)
                    if expected_vb < sub.Vb_max - 1e-3:
                        self.assertLess(abs(res.e_final), 3.0)
                        self.assertLess(abs(res.v_final - v_ref), 0.03)

    def test_measurement_and_error_equations_exact(self) -> None:
        sub = SUBMARINES[1]
        res = simulate(sub, v_ref=2.0, kp=sub.default_kp, Ti=sub.default_Ti, h0=0.5)
        self.assertTrue(np.allclose(res.Vb, sub.A * res.h))
        self.assertTrue(np.allclose(res.e, res.Vb_target - res.Vb))

    def test_physical_and_actuator_limits_respected(self) -> None:
        sub = SUBMARINES[1]
        res = simulate(sub, v_ref=2.8, kp=0.5, Ti=10.0, h0=0.0)
        self.assertTrue(np.all(res.h >= 0.0))
        self.assertTrue(np.all(res.h <= sub.h_max + 1e-9))
        self.assertTrue(np.all(res.Vb >= 0.0))
        self.assertTrue(np.all(res.Vb <= sub.Vb_max + 1e-9))
        self.assertTrue(np.all(res.u >= U_MIN))
        self.assertTrue(np.all(res.u <= U_MAX))
        self.assertTrue(np.all(res.Qd >= 0.0))
        self.assertTrue(np.all(res.Qo >= 0.0))
        self.assertTrue(np.all(res.Qd <= sub.Qd_max + 1e-9))
        self.assertTrue(np.all(res.Qo <= sub.Qd_max + 1e-9))

    def test_plot_labels_lowercase_and_no_vs_in_both_themes(self) -> None:
        sub = SUBMARINES[1]
        res = simulate(sub, v_ref=2.0, kp=sub.default_kp, Ti=sub.default_Ti)
        for dark_mode in (True, False):
            with self.subTest(dark_mode=dark_mode):
                fig = Figure(figsize=(8.6, 6.8), dpi=100)
                plot_results(fig, res, dark_mode=dark_mode)

                texts: list[str] = []
                for ax in fig.get_axes():
                    if ax.get_title():
                        texts.append(ax.get_title())
                    if ax.get_title(loc="left"):
                        texts.append(ax.get_title(loc="left"))
                    if ax.get_xlabel():
                        texts.append(ax.get_xlabel())
                    if ax.get_ylabel():
                        texts.append(ax.get_ylabel())
                    legend = ax.get_legend()
                    if legend is not None:
                        for text_obj in legend.get_texts():
                            texts.append(text_obj.get_text())
                    for text_obj in ax.texts:
                        texts.append(text_obj.get_text())

                self.assertGreaterEqual(len(texts), 12)
                for text in texts:
                    self.assertNotIn("vs", text.lower(), f"Niedozwolone 'vs' w opisie: {text}")
                    without_units = _strip_unit_brackets(text)
                    self.assertEqual(
                        without_units,
                        without_units.lower(),
                        f"Wielkie litery w opisie wykresu: {text}",
                    )

    def test_3d_renderer_frames_for_all_submarines_and_cameras(self) -> None:
        for sub in SUBMARINES:
            mesh = SubmarineMesh(scale=submarine_scale(sub))
            for depth, vel, br in ((0.0, 0.0, 0.0), (24.0, 2.0, 0.5), (SEABED_DEPTH, 0.0, 0.7)):
                cam = Camera3D(azimuth_deg=-64.0, elevation_deg=16.0, distance=122.0)
                img = render_3d_frame(640, 400, cam, mesh, depth, vel, br, anim_t=1.5)
                self.assertEqual(img.size, (640, 400))
                self.assertEqual(img.mode, "RGB")

        mesh = SubmarineMesh(scale=1.0)
        for az, el, dist in ((25.0, 35.0, 90.0), (145.0, 5.0, 180.0)):
            cam = Camera3D(azimuth_deg=az, elevation_deg=el, distance=dist)
            img = render_3d_frame(640, 400, cam, mesh, 20.0, 1.5, 0.4, anim_t=2.0)
            self.assertEqual(img.size, (640, 400))


if __name__ == "__main__":
    unittest.main()
