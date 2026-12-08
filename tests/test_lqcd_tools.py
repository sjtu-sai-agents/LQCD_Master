"""Comprehensive test suite for `plugins/lqcd-master/lqcd_tools` and `mcp/server.py`.

Runs cleanly under BOTH:
  - `python3 -m unittest tests/test_lqcd_tools.py` (bare stdlib Python 3.14+)
  - `/usr/bin/python3 -m pytest tests/test_lqcd_tools.py` (Python 3.9+ with NumPy)
"""

from __future__ import annotations

import importlib.resources as importlib_resources
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_ROOT = REPO_ROOT / "plugins" / "lqcd-master"
MCP_SERVER_PATH = PLUGIN_ROOT / "mcp" / "server.py"

if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None

from lqcd_tools import (
    BASIS_VAR_INFO,
    degrand_rossi_matrix,
    generate_baryon_2pt,
    generate_baryon_3pt,
    generate_meson_2pt,
    generate_meson_3pt,
    generate_multi_hadron_2pt,
    get_ensemble_preset,
    parse_gamma,
    probe_gauge_header,
    render_slurm_script,
    verify_lqcd_script,
)
from lqcd_tools.gamma import matmul4, validate_tseq
from lqcd_tools.wicklib.adjacency import AdjacencyTerm
from lqcd_tools.wicklib.correlator import Correlator, WickComplexityError
from lqcd_tools.wicklib.gamma import Gamma
from lqcd_tools.wicklib.index import ColorIndex, SpinIndex
from lqcd_tools.wicklib.operator import Diquark, Quark, QuarkBilinear, SpinProjector
from lqcd_tools.wicklib.quark import QuarkField, QuarkSmearing
from lqcd_tools.wicklib.tensor import ColorDeltaTensor, SpinGammaTensor
from lqcd_tools.yaml_compat import _fallback_safe_load


def _mat_close(a: list[list[complex]], b: list[list[complex]], tol: float = 1e-12) -> bool:
    for r in range(4):
        for c in range(4):
            if abs(a[r][c] - b[r][c]) > tol:
                return False
    return True


def _mat_scale(s: complex, a: list[list[complex]]) -> list[list[complex]]:
    return [[s * a[r][c] for c in range(4)] for r in range(4)]


def _mat_T(a: list[list[complex]]) -> list[list[complex]]:
    return [[a[c][r] for c in range(4)] for r in range(4)]


def _mat_H(a: list[list[complex]]) -> list[list[complex]]:
    return [[a[c][r].conjugate() for c in range(4)] for r in range(4)]


# ===========================================================================
# 1. Packaging & Pure-Stdlib Hygiene
# ===========================================================================


class TestPackagingHygiene(unittest.TestCase):
    def test_no_symlinks_or_dead_files_in_entire_plugin_tree(self) -> None:
        self.assertTrue(PLUGIN_ROOT.is_dir(), f"Missing plugin root: {PLUGIN_ROOT}")
        # Walk the ENTIRE plugin root for zero symlinks or dead backup artifacts
        for p in PLUGIN_ROOT.rglob("*"):
            self.assertFalse(p.is_symlink(), f"Forbidden symlink found: {p}")
            self.assertNotIn("_to_delete", p.parts, f"Dead backup dir found: {p}")
            self.assertFalse(p.name.endswith(".old"), f"Dead backup file found: {p}")
        # Bundled data lives inside lqcd_tools/data/ (wheel-safe) and legacy configs/ is removed
        self.assertTrue((PLUGIN_ROOT / "lqcd_tools" / "data" / "ensemble_presets.yaml").is_file())
        self.assertTrue((PLUGIN_ROOT / "lqcd_tools" / "data" / "default_cluster.yaml").is_file())
        self.assertFalse((PLUGIN_ROOT / "configs").exists())

    def test_importlib_resources_and_stdlib_yaml_parser_loads_data(self) -> None:
        data_pkg = importlib_resources.files("lqcd_tools.data")
        presets_text = data_pkg.joinpath("ensemble_presets.yaml").read_text(encoding="utf-8")
        presets = _fallback_safe_load(presets_text)
        self.assertIsInstance(presets, dict)
        self.assertEqual(
            set(presets.keys()),
            {"C24P29", "F32P30", "G36P29", "H48P32", "C48P14", "C32P23", "F32P21"},
        )
        c24 = presets["C24P29"]
        self.assertEqual(c24["dimensions"], [24, 24, 24, 72])
        self.assertEqual(c24["process_grid"], [1, 1, 1, 4])
        self.assertEqual(c24["mpi_num"], 4)
        self.assertAlmostEqual(c24["quark_mass"]["strange"], -0.2356)
        self.assertEqual(c24["multigrid"], [[6, 6, 6, 3], [4, 4, 4, 6]])

        cluster_text = data_pkg.joinpath("default_cluster.yaml").read_text(encoding="utf-8")
        cluster = _fallback_safe_load(cluster_text)
        self.assertEqual(cluster["slurm"]["partition"], "kshdexclu16")
        self.assertTrue(cluster["slurm"]["exclusive"])
        self.assertEqual(cluster["runtime"]["exports"]["HCC_AMDGPU_TARGET"], "gfx906")
        self.assertEqual(len(cluster["runtime"]["modules"]), 6)

    def test_yaml_fallback_booleans_and_strict_rejections(self) -> None:
        parsed = _fallback_safe_load("a: yes\nb: no\nc: on\nd: off\ne: YES\nf: No\ng: 'no'\n")
        self.assertIs(parsed["a"], True)
        self.assertIs(parsed["b"], False)
        self.assertIs(parsed["c"], True)
        self.assertIs(parsed["d"], False)
        self.assertIs(parsed["e"], True)
        self.assertIs(parsed["f"], False)
        self.assertEqual(parsed["g"], "no")

        trailing = _fallback_safe_load("a: [1, 2,]\nb: {x: 1,}\n")
        self.assertEqual(trailing, {"a": [1, 2], "b": {"x": 1}})

        # Tabs, multi-document streams, unclosed/malformed flow collections, and unconsumed lines MUST raise ValueError
        for bad_yaml in (
            "a:\n\tb: 1\n",
            "a: 1\n---\nb: 2\n",
            "---\n---\na: 1\n",
            "a: 1\n...\nb: 2\n",
            "a: [1, 2\n",
            "a: [1,,2]\n",
            "a: [1,,]\n",
            "a: [,,]\n",
            "a: {x: 1,, y: 2}\n",
            "a: {x: 1,,}\n",
            "a: {x: 1\n",
            "a: 1\nmalformed_line_without_colon\nb: 2\n",
            "a: 1\n  unexpected_indent: 2\n",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject malformed YAML: {bad_yaml!r}"):
                _fallback_safe_load(bad_yaml)

    def test_isolated_wheel_build_and_package_data_load(self) -> None:
        """Build an actual wheel in a temporary staging dir, unpack it into an isolated site-packages
        with ZERO checkout paths on PYTHONPATH, and verify both bundled YAML resources load cleanly."""
        uv_bin = shutil.which("uv")
        has_setuptools = False
        try:
            import setuptools.build_meta  # type: ignore  # noqa: F401
            has_setuptools = True
        except ImportError:
            pass
        if not uv_bin and not has_setuptools:
            self.skipTest("Neither uv nor setuptools build backend is available")

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            src = t / "src"
            src.mkdir(parents=True)
            for fn in ("pyproject.toml", "README.md"):
                shutil.copy2(PLUGIN_ROOT / fn, src / fn)
            shutil.copytree(
                PLUGIN_ROOT / "lqcd_tools",
                src / "lqcd_tools",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            dist = t / "dist"
            dist.mkdir()

            if uv_bin:
                build_proc = subprocess.run(
                    [uv_bin, "build", "--wheel", "--offline", "--out-dir", str(dist), str(src)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if build_proc.returncode != 0:
                    if has_setuptools:
                        build_proc = subprocess.run(
                            [
                                sys.executable,
                                "-c",
                                "import os, setuptools.build_meta as bm; "
                                f"os.chdir({str(src)!r}); bm.build_wheel({str(dist)!r})",
                            ],
                            capture_output=True,
                            text=True,
                            timeout=30,
                        )
                    else:
                        self.skipTest(f"Offline uv wheel build unavailable in this environment: {build_proc.stderr}")
                self.assertEqual(build_proc.returncode, 0, f"Wheel build failed: {build_proc.stderr}")
            else:
                build_proc = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import os, setuptools.build_meta as bm; "
                        f"os.chdir({str(src)!r}); bm.build_wheel({str(dist)!r})",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )

            wheels = list(dist.glob("lqcd_master-*.whl"))
            self.assertEqual(len(wheels), 1, f"Expected 1 built wheel, got {wheels}")
            whl = wheels[0]

            # 1) Verify both YAML defaults are actually inside the built wheel archive
            with zipfile.ZipFile(whl, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("lqcd_tools/data/ensemble_presets.yaml", names)
                self.assertIn("lqcd_tools/data/default_cluster.yaml", names)
                site = t / "site"
                zf.extractall(site)

            # 2) Import from isolated unpacked wheel ONLY (checkout cleared from PYTHONPATH & cwd)
            run_dir = t / "run"
            run_dir.mkdir()
            env = dict(os.environ)
            env["PYTHONPATH"] = str(site)
            env.pop("LQCD_ENSEMBLE_PRESETS", None)
            env.pop("LQCD_CLUSTER_CONFIG", None)
            probe_code = (
                "import json, lqcd_tools; "
                "from lqcd_tools import get_ensemble_preset, render_slurm_script; "
                "p = get_ensemble_preset('C24P29'); "
                "s = render_slurm_script(preset='C24P29', mode='test'); "
                "print(json.dumps({'file': lqcd_tools.__file__, 'p': p, 's': s}))"
            )
            proc = subprocess.run(
                [sys.executable, "-c", probe_code],
                cwd=str(run_dir),
                env=env,
                text=True,
                capture_output=True,
                timeout=15,
                check=True,
            )
            data = json.loads(proc.stdout)
            self.assertTrue(
                str(Path(data["file"]).resolve()).startswith(str(site.resolve())),
                f"Expected import from isolated wheel site {site}, got {data['file']}",
            )
            self.assertTrue(data["p"]["ok"], data["p"])
            self.assertAlmostEqual(data["p"]["quark_mass"]["strange"], -0.2356)
            self.assertIn("lqcd_tools.data", data["p"]["presets_source"])
            self.assertTrue(data["s"]["ok"], data["s"])
            self.assertIn("lqcd_tools.data", data["s"]["cluster_config_source"])


# ===========================================================================
# 1b. Wicklib Algebra, Equivalence Classes, Links, Smearing, & Work Bound
# ===========================================================================


class TestWicklibRegressions(unittest.TestCase):
    def test_spin_projector_difference_does_not_cancel_and_matches_gt(self) -> None:
        def _baryon(loc: str, si: SpinIndex):
            c = ColorIndex.new()
            return Diquark(QuarkField("u"), QuarkField("d"), Gamma(5)).at(loc, c) * Quark(
                QuarkField("s"), Gamma(0)
            ).at(loc, si, c)

        si_x, si_y = SpinIndex.new(), SpinIndex.new()
        w_snk = _baryon("x", si_x)
        w_src = _baryon("y", si_y).adjoint()
        p_diff = SpinProjector.P_plus(si_y, si_x) - SpinProjector.P_minus(si_y, si_x)
        corr_diff = Correlator(p_diff * w_snk * w_src)
        corr_diff.simplify(degenerate=False)
        self.assertEqual(len(corr_diff.terms), 2, "P_plus - P_minus MUST NOT cancel in simplify()")

        # Algebraically P_plus - P_minus = Gt = gamma(8)
        gt_factors = [1 if i == 8 else 0 for i in range(16)]
        gt_op = SpinProjector(gt_factors, si_y, si_x)
        corr_gt = Correlator(gt_op * w_snk * w_src)
        corr_gt.simplify(degenerate=False)
        self.assertEqual(len(corr_gt.terms), 1)

        if np is not None:
            rng = np.random.default_rng(77)
            mats = {
                "propag_u_x_y": rng.normal(size=(4, 4, 3, 3)) + 1j * rng.normal(size=(4, 4, 3, 3)),
                "propag_d_x_y": rng.normal(size=(4, 4, 3, 3)) + 1j * rng.normal(size=(4, 4, 3, 3)),
                "propag_s_x_y": rng.normal(size=(4, 4, 3, 3)) + 1j * rng.normal(size=(4, 4, 3, 3)),
                "gamma(5)": np.asarray(degrand_rossi_matrix(5), dtype=np.complex128),
                "gamma(8)": np.asarray(degrand_rossi_matrix(8), dtype=np.complex128),
                "P_plus": 0.5 * (np.eye(4) + np.asarray(degrand_rossi_matrix(8), dtype=np.complex128)),
                "P_minus": 0.5 * (np.eye(4) - np.asarray(degrand_rossi_matrix(8), dtype=np.complex128)),
            }
            eps = np.zeros((3, 3, 3), dtype=np.complex128)
            eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
            eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
            mats["epsilon"] = eps

            def _eval(corr_obj: Correlator) -> complex:
                from lqcd_tools.wicklib.tensor import SpinProjectorTensor

                tot = 0j
                for t in corr_obj.terms:
                    fac, subs, ops = t.to_einsum()
                    s_clean = subs.replace("...", "")
                    proj_mats = [
                        sum(
                            f * np.asarray(degrand_rossi_matrix(i), dtype=np.complex128)
                            for i, f in enumerate(ten.factors)
                            if f != 0
                        )
                        for ten in t.tensors
                        if isinstance(ten, SpinProjectorTensor)
                    ]
                    proj_iter = iter(proj_mats)
                    args = []
                    for op in ops:
                        if op == "projector":
                            args.append(next(proj_iter))
                        elif op in mats:
                            args.append(mats[op])
                        else:
                            raise KeyError(f"Unexpected wicklib operand: {op!r}")
                    tot += fac * complex(np.einsum(s_clean, *args))
                return tot

            self.assertAlmostEqual(_eval(corr_diff), _eval(corr_gt), places=11)

    def test_source_and_sink_wilson_links_preserve_transport_direction(self) -> None:
        # Sink quark displaced x->w (prefix W(x,w)); source antiquark displaced y->z (suffix W(z,y))
        snk = QuarkBilinear(QuarkField("u"), QuarkField.link("s", "w"), Gamma(15)).at("x")
        src = QuarkBilinear(QuarkField("u"), QuarkField.link("s", "z"), Gamma(15)).at("y")
        corr = Correlator(snk * src.adjoint())
        corr.simplify(degenerate=False)
        self.assertEqual(len(corr.terms), 1)
        _, _, ops = corr.terms[0].to_einsum()
        linked_ops = [op for op in ops if "propag_s" in op]
        self.assertEqual(len(linked_ops), 1)
        # Must emit W_x_w on left and W_z_y on right (NOT double-reversed W_y_z!)
        self.assertEqual(linked_ops[0], "W_x_w_propag_s_w_z_W_z_y")

    def test_smearing_rho_preserved_in_operands(self) -> None:
        def _bilinear(rho: str) -> list[str]:
            snk = QuarkBilinear(QuarkField("u", QuarkSmearing(rho)), QuarkField("d"), Gamma(15)).at("x")
            src = QuarkBilinear(QuarkField("u", QuarkSmearing(rho)), QuarkField("d"), Gamma(15)).at("y")
            corr = Correlator(snk * src.adjoint())
            corr.simplify(degenerate=False)
            _, _, ops = corr.terms[0].to_einsum()
            return ops

        ops_2 = _bilinear("2.0")
        ops_4 = _bilinear("4.0")
        self.assertNotEqual(ops_2, ops_4)
        self.assertTrue(any("S_2.0_propag_u_y_x_S_2.0" in op for op in ops_2))
        self.assertTrue(any("S_4.0_propag_u_y_x_S_4.0" in op for op in ops_4))

    def test_delta_equivalence_order_independent(self) -> None:
        # G1_{a,b}, G2_{c,d}, delta_{b,c}, delta_{d,a} plus a closed color delta loop (trace = 3)
        term = AdjacencyTerm(
            0,
            1,
            [
                SpinGammaTensor(Gamma(1), "a", "b"),
                SpinGammaTensor(Gamma(8), "c", "d"),
                SpinGammaTensor(Gamma(0), "b", "c"),
                SpinGammaTensor(Gamma(0), "d", "a"),
                ColorDeltaTensor("ca", "cb"),
                ColorDeltaTensor("cc", "cd"),
                ColorDeltaTensor("cb", "cc"),
                ColorDeltaTensor("cd", "ca"),
            ],
        )
        fac, subs, ops = term.to_einsum()
        self.assertEqual(fac, 3)
        self.assertEqual(len(ops), 2)
        in_parts = subs.split("->")[0].split(",")
        self.assertEqual(in_parts[0][1], in_parts[1][0])
        self.assertEqual(in_parts[1][1], in_parts[0][0])

    def test_wick_complexity_limit_blocks_combinatorial_blowup(self) -> None:
        # 4 identical u-quarks in 2+2 meson system -> 4! = 24 pairings > max_pairings=10
        res = generate_multi_hadron_2pt(
            [
                {"type": "meson", "flavors": ["u", "u"], "gamma": "g5"},
                {"type": "meson", "flavors": ["u", "u"], "gamma": "g5"},
            ],
            max_pairings=10,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_code"], "wick_complexity_limit")

        # Connected dead-branch regression (Round 2 P1 #1):
        # 7 neutral u + 1 neutral d at sink vs 7 neutral u + 1 neutral s at source ->
        # infeasible cross-location matching MUST fail immediately (0 dead-branch blowup!)
        sink_7u1d = [{"type": "meson", "flavors": ["u", "u"], "gamma": "g5"}] * 7 + [
            {"type": "meson", "flavors": ["d", "d"], "gamma": "g5"}
        ]
        src_7u1s = [{"type": "meson", "flavors": ["u", "u"], "gamma": "g5"}] * 7 + [
            {"type": "meson", "flavors": ["s", "s"], "gamma": "g5"}
        ]
        r_dead = generate_multi_hadron_2pt(
            sink_7u1d, source_specs=src_7u1s, connected_only=True, max_pairings=1
        )
        self.assertFalse(r_dead["ok"])

        # Feasible huge connected case with connected_only=True, max_pairings=1 MUST hit complexity limit
        sink_8u = [{"type": "meson", "flavors": ["u", "u"], "gamma": "g5"}] * 8
        r_huge_conn = generate_multi_hadron_2pt(sink_8u, connected_only=True, max_pairings=1)
        self.assertFalse(r_huge_conn["ok"])
        self.assertEqual(r_huge_conn["error_code"], "wick_complexity_limit")

    def test_closed_delta_loops_preserve_spin_and_color_trace_dimensions(self) -> None:
        # delta_{ij} delta_{ji} delta_{ab} delta_{ba} = Tr(I_4) * Tr(I_3) = 4 * 3 = 12
        term = AdjacencyTerm(
            0,
            1,
            [
                SpinGammaTensor(Gamma(0), "i", "j"),
                SpinGammaTensor(Gamma(0), "j", "i"),
                ColorDeltaTensor("a", "b"),
                ColorDeltaTensor("b", "a"),
            ],
        )
        fac1, subs1, ops1 = term.to_einsum()
        self.assertEqual(fac1, 12)
        self.assertEqual(subs1, "->")
        self.assertEqual(ops1, ["1"])

        fac2, idx2, ops2 = term.to_einsum_interleaved()
        self.assertEqual(fac2, 12)
        self.assertEqual(idx2, [()])
        self.assertEqual(ops2, ["1"])

        if np is not None:
            unit = np.asarray(1.0, dtype=np.complex128)
            self.assertAlmostEqual(fac1 * complex(np.einsum(subs1, unit)), 12.0 + 0j, places=12)
            self.assertAlmostEqual(fac2 * complex(np.einsum(unit, idx2[0], ())), 12.0 + 0j, places=12)

    def test_exact_large_integer_projector_coefficients_do_not_collide(self) -> None:
        c1, c2 = ColorIndex.new(), ColorIndex.new()
        sx, sy = SpinIndex.new(), SpinIndex.new()
        w_snk = Diquark(QuarkField("u"), QuarkField("d"), Gamma(5)).at("x", c1) * Quark(
            QuarkField("s"), Gamma(0)
        ).at("x", sx, c1)
        w_src = (
            Diquark(QuarkField("u"), QuarkField("d"), Gamma(5)).at("y", c2)
            * Quark(QuarkField("s"), Gamma(0)).at("y", sy, c2)
        ).adjoint()
        f_a = [0] * 16
        f_b = [0] * 16
        f_a[0] = (1 << 53) + 1
        f_b[0] = 1 << 53
        p_diff = SpinProjector(f_a, sy, sx) - SpinProjector(f_b, sy, sx)
        corr = Correlator(p_diff * w_snk * w_src)
        corr.simplify(degenerate=False)
        self.assertEqual(
            len(corr.terms),
            2,
            "Projectors with identity coeffs 2**53+1 and 2**53 must NOT collide in simplify()",
        )


# ===========================================================================
# 2. DeGrand-Rossi Gamma Bitmask Algebra & Strict Parser
# ===========================================================================


class TestGammaAlgebra(unittest.TestCase):
    def test_all_256_products_and_conjugations_exact(self) -> None:
        g4 = degrand_rossi_matrix(8)
        for a in range(16):
            ma = degrand_rossi_matrix(a)
            ga = Gamma(a)
            # Transpose, Hermitian, Dirac conjugate
            self.assertTrue(
                _mat_close(_mat_T(ma), _mat_scale(ga.T.factor, degrand_rossi_matrix(ga.T.index))),
                f"Transpose mismatch at bitmask {a}",
            )
            self.assertTrue(
                _mat_close(_mat_H(ma), _mat_scale(ga.H.factor, degrand_rossi_matrix(ga.H.index))),
                f"Hermitian mismatch at bitmask {a}",
            )
            md = matmul4(matmul4(g4, _mat_H(ma)), g4)
            self.assertTrue(
                _mat_close(md, _mat_scale(ga.D.factor, degrand_rossi_matrix(ga.D.index))),
                f"Dirac conjugate mismatch at bitmask {a}",
            )
            for b in range(16):
                mb = degrand_rossi_matrix(b)
                prod_w = ga @ Gamma(b)
                prod_m = matmul4(ma, mb)
                self.assertTrue(
                    _mat_close(prod_m, _mat_scale(prod_w.factor, degrand_rossi_matrix(prod_w.index))),
                    f"Product mismatch for ({a}, {b})",
                )

    def test_critical_bitmask_identities(self) -> None:
        expected = {
            "I4": (0, 1),
            "gamma0": (0, 1),
            "g1": (1, 1),
            "gamma_x": (1, 1),
            "g2": (2, 1),
            "gamma_y": (2, 1),
            "g1g2": (3, 1),
            "g3": (4, 1),
            "gamma_z": (4, 1),
            "Cg5": (5, 1),
            "C@gamma_5": (5, 1),
            "g4": (8, 1),
            "gamma_t": (8, 1),
            "Cmat": (10, 1),
            "gamma_y@gamma_t": (10, 1),
            "Cg1": (11, 1),
            "C@gamma_x": (11, 1),
            "g1C": (11, 1),
            "gamma_x@C": (11, 1),
            "g1g5": (14, 1),
            "gamma_x@gamma_5": (14, 1),
            "g2g5": (13, -1),
            "g3g5": (11, 1),
            "g4g5": (7, -1),
            "gtg5": (7, -1),
            "g5g4": (7, 1),
            "gamma5": (15, 1),
            "g5": (15, 1),
        }
        for name, (exp_idx, exp_fac) in expected.items():
            sp = parse_gamma(name)
            self.assertEqual((sp.index, sp.factor), (exp_idx, exp_fac), f"Failed for {name}")
            # Verify BASIS_VAR_INFO covers every bitmask 0..15
            self.assertIn(sp.index, BASIS_VAR_INFO)

    def test_unknown_gamma_raises_never_silently_falls_back(self) -> None:
        for bad in (
            "",
            "   ",
            "gamma99",
            "g9",
            "foo",
            "gamma(16)",
            "gamma(-1)",
            "C@foo",
            "g5@",
            "@g5",
            "g5@@g1",
            "g5*",
            "*g5",
            "g5\n@g1",
            "g5\n",
            "g5\r",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject invalid gamma {bad!r}"):
                parse_gamma(bad)
        with self.assertRaises(ValueError):
            generate_meson_2pt("u", "d", gamma_snk="vector\n")

    def test_validate_tseq_strict(self) -> None:
        self.assertEqual(validate_tseq(0), "0")
        self.assertEqual(validate_tseq(8), "8")
        self.assertEqual(validate_tseq("12"), "12")
        self.assertEqual(validate_tseq("t_sink"), "t_sink")
        for bad in (-1, True, False, "", "int(8)", "def", "8; import os", "t_sink + 1", "٢"):
            with self.assertRaises(ValueError, msg=f"Should reject invalid tseq {bad!r}"):
                validate_tseq(bad)  # type: ignore[arg-type]


# ===========================================================================
# 3. All 5 Contraction Generators (Compile + Physics + Numerical Cross-Check)
# ===========================================================================


class TestContractionGenerators(unittest.TestCase):
    def test_meson_2pt_all_local_and_nonlocal_benchmark_tasks(self) -> None:
        # Local mesons: tasks 1..8
        ps_cases = [
            ("u", "d"),  # pion
            ("s", "u"),  # kaon
            ("s", "s"),  # eta_s
            ("c", "c"),  # eta_c
            ("d", "c"),  # D+
            ("s", "c"),  # D_s
        ]
        for anti, q in ps_cases:
            res = generate_meson_2pt(anti, q, gamma_snk="gamma5", gamma_src="gamma5")
            self.assertTrue(res["ok"], res)
            compile(res["code"], "<meson_2pt_ps>", "exec")
            # Positive correlator convention (NO leading minus sign!)
            self.assertEqual(res["terms"][0]["sign"], 1)
            self.assertIn("c2_local = contract(", res["code"])
            self.assertNotIn("c2_local = -contract(", res["code"])
            if anti == q:
                self.assertTrue(res["disconnected_omitted"])

        # Vector averaging: rho, J/psi (local) and rho, J/psi, D*, D_s* (nonlocal)
        for anti, q, nonloc in [
            ("u", "d", False),
            ("c", "c", False),
            ("u", "d", True),
            ("c", "c", True),
            ("d", "c", True),
            ("s", "c", True),
        ]:
            res = generate_meson_2pt(anti, q, gamma_snk="vector", gamma_src="vector", nonlocal_shift=nonloc)
            self.assertTrue(res["ok"], res)
            compile(res["code"], "<meson_2pt_vec>", "exec")
            code_no_comments = "\n".join(
                ln for ln in res["code"].splitlines() if not ln.lstrip().startswith("#")
            )
            self.assertIn("gamma.gamma(1)", code_no_comments)
            self.assertIn("gamma.gamma(2)", code_no_comments)
            self.assertIn("gamma.gamma(4)", code_no_comments)
            self.assertNotIn("gamma.gamma(3)", code_no_comments)
            if nonloc:
                self.assertIn("_shift.data", res["code"])

        # Composite gammas (New_DA_diagonal gtg5, axial g1g5, asymmetric g4g5/g5)
        for gs, gsrc in [("gtg5", "gtg5"), ("g1g5", "g1g5"), ("gamma_x@gamma_5", "gamma_x@gamma_5"), ("g4g5", "g5")]:
            res = generate_meson_2pt("u", "d", gamma_snk=gs, gamma_src=gsrc)
            self.assertTrue(res["ok"], res)
            compile(res["code"], "<meson_2pt_comp>", "exec")

    def test_baryon_2pt_all_benchmark_tasks_and_fermi_check(self) -> None:
        # All 12 baryon tasks in benchmark/2pt_local (tasks 9..20)
        baryon_cases = [
            ("u", "d", "u", "Cg5", None, "I4", "P_plus", 2),   # proton
            ("u", "d", "s", "Cg5", None, "I4", "P_plus", 1),   # Lambda
            ("d", "s", "s", "Cg5", None, "I4", "P_plus", 2),   # Xi-
            ("u", "u", "s", "Cg1", None, "I4", "P_plus", 2),   # Sigma+
            ("d", "d", "s", "Cg1", None, "I4", "P_plus", 2),   # Sigma-
            ("u", "d", "c", "Cg5", None, "I4", "P_plus", 1),   # Lambda_c
            ("u", "s", "c", "Cg5", None, "I4", "P_plus", 1),   # Xi_c+
            ("d", "s", "c", "Cg5", None, "I4", "P_plus", 1),   # Xi_c0
            ("s", "s", "c", "Cg1", "g1C", "I4", "P_plus", 2),  # Omega_c0 (asymmetric C@Gx, Gx@C)
            ("u", "d", "c", "Cg1", "g1C", "I4", "P_plus", 1),  # Sigma_c+
            ("d", "c", "c", "Cg5", None, "I4", "P_plus", 2),   # Xi_cc
            ("s", "c", "c", "Cg5", None, "I4", "P_plus", 2),   # Omega_cc
            # Also test P_minus & non-trivial c_gamma
            ("u", "d", "u", "Cg5", None, "I4", "P_minus", 2),
            ("u", "d", "s", "Cg5", None, "g5", "P_plus", 1),
        ]
        for qa, qb, qc, dgs, dgsrc, cg, proj, exp_ntopo in baryon_cases:
            res = generate_baryon_2pt(
                qa, qb, qc, diquark_gamma=dgs, diquark_gamma_src=dgsrc, c_gamma=cg, projector=proj
            )
            self.assertTrue(res["ok"], f"Failed for {(qa, qb, qc, dgs, proj)}: {res}")
            self.assertEqual(res["n_topologies"], exp_ntopo)
            compile(res["code"], "<baryon_2pt>", "exec")
            if proj == "P_minus":
                self.assertIn("0.5 * (I4 - Gt)", res["code"])
            else:
                self.assertIn("0.5 * (I4 + Gt)", res["code"])

        # CRITICAL Fermi-statistics check: identical-flavor diquark with Cg5 or C MUST error!
        for qa, qb, qc, dg in [
            ("d", "d", "s", "Cg5"),
            ("s", "s", "c", "Cg5"),
            ("u", "u", "s", "Cg5"),
            ("c", "c", "u", "C"),
        ]:
            res = generate_baryon_2pt(qa, qb, qc, diquark_gamma=dg)
            self.assertFalse(res["ok"])
            self.assertEqual(res["error_code"], "vanishing_identical_flavor_diquark")
            self.assertIn("Cg1", res["recommendation"])

    def test_meson_3pt_all_13_benchmark_tasks_and_quark_spectator(self) -> None:
        # All 13 benchmark/3pt_meson tasks x {Gx, GxG5}
        tasks_13 = [
            ("u", "c", "u", "s", "s", "c", "g5", "g5"),  # 1: D0 -> K-
            ("u", "c", "u", "d", "d", "c", "g5", "g5"),  # 2: D0 -> pi-
            ("u", "b", "u", "c", "c", "b", "g5", "g5"),  # 3: B- -> D0
            ("u", "b", "u", "s", "s", "b", "g5", "g5"),  # 4: B- -> K-
            ("u", "b", "u", "d", "d", "b", "g5", "g5"),  # 5: B- -> pi-
            ("u", "c", "u", "s", "s", "c", "g1", "g5"),  # 6: D0 -> K*-
            ("u", "b", "u", "s", "s", "b", "g1", "g5"),  # 7: B- -> K*-
            ("s", "c", "s", "s", "s", "c", "g1", "g5"),  # 8: Ds+ -> phi
            ("s", "c", "s", "c", "c", "c", "g5", "g5"),  # 9: Ds+ -> Ds+
            ("s", "b", "s", "c", "c", "b", "g5", "g5"),  # 10: anti-Bs0 -> Ds+
            ("u", "s", "u", "d", "d", "s", "g5", "g5"),  # 11: K- -> pi-
            ("u", "c", "u", "u", "u", "c", "g5", "g5"),  # 12: D0 -> eta_u
            ("c", "b", "c", "c", "c", "b", "g1", "g5"),  # 13: Bc- -> J/psi
        ]
        for sa, sq, ka, kq, ca, cq, gs, gsrc in tasks_13:
            for gcur in ("gamma_x", "gamma_x@gamma_5"):
                res = generate_meson_3pt(sa, sq, ka, kq, ca, cq, gamma_snk=gs, gamma_src=gsrc, gamma_cur=gcur, tseq=8)
                self.assertTrue(res["ok"], f"Failed {(sa, sq, ka, kq, gcur)}: {res}")
                code = res["code"]
                compile(code, "<meson_3pt>", "exec")
                self.assertIn(".conj().T", code)
                self.assertIn(".useGauge(gauge_stout):", code)
                self.assertNotIn("arrayAsNumpy", code)
                self.assertIn("three_pt_local.get()", code)
                # Ensure NO dagger on B
                self.assertNotIn("B.data.conj()", code)
                # Verify static_check sees zero meson-3pt errors on generated snippet
                self.assertEqual(res["n_topologies"], 1)

        # Quark-spectator meson 3pt: bar(b) G5 u -> bar(c) G5 u via bar(b) Gx c
        res_q = generate_meson_3pt("b", "u", "c", "u", "b", "c", gamma_snk="g5", gamma_src="g5", gamma_cur="g1", tseq=8)
        self.assertTrue(res_q["ok"], res_q)
        self.assertEqual(res_q["topologies"][0]["mode"], "quark_spectator")
        self.assertNotIn("on prop_seq ONLY", res_q["code"])
        self.assertIn("prop_fwd", res_q["code"])
        compile(res_q["code"], "<meson_3pt_qspec>", "exec")

    def test_baryon_3pt_all_15_benchmark_tasks_and_variants(self) -> None:
        # All 15 tasks in benchmark/3pt_baryon
        tasks_15 = [
            (("u", "d", "u"), ("u", "d", "u"), "u", "u", "gamma_x", 4),         # 1: p->p V
            (("u", "d", "u"), ("u", "d", "u"), "u", "u", "gamma_x@gamma_5", 4), # 2: p->p A
            (("u", "d", "s"), ("u", "d", "s"), "s", "s", "gamma_x", 1),         # 3: L->L V
            (("u", "d", "s"), ("u", "d", "s"), "s", "s", "gamma_x@gamma_5", 1), # 4: L->L A
            (("u", "d", "s"), ("u", "d", "u"), "u", "s", "gamma_x", 2),         # 5: L->p V
            (("u", "d", "c"), ("u", "d", "s"), "s", "c", "gamma_x", 1),         # 6: Lc->L V
            (("d", "s", "c"), ("d", "s", "s"), "s", "c", "gamma_x", 2),         # 7: Xic->Xi V
            (("u", "d", "b"), ("u", "d", "c"), "c", "b", "gamma_x", 1),         # 8: Lb->Lc V
            (("u", "d", "b"), ("u", "d", "s"), "s", "b", "gamma_x", 1),         # 9: Lb->L V
            (("u", "d", "b"), ("u", "d", "u"), "u", "b", "gamma_x", 2),         # 10: Lb->p V
            (("d", "s", "s"), ("u", "d", "s"), "u", "s", "gamma_x", 2),         # 11: Xi->L V
            (("u", "d", "s"), ("u", "d", "u"), "u", "s", "gamma_x@gamma_5", 2), # 12: L->p A
            (("u", "c", "c"), ("u", "s", "c"), "s", "c", "gamma_x", 2),         # 13: Xicc->Xic V
            (("u", "d", "b"), ("u", "d", "c"), "c", "b", "gamma_x@gamma_5", 1), # 14: Lb->Lc A
            (("d", "s", "s"), ("u", "d", "s"), "u", "s", "gamma_x@gamma_5", 2), # 15: Xi->L A
        ]
        for src_q, snk_q, co, ci, gcur, exp_n in tasks_15:
            res = generate_baryon_3pt(*src_q, *snk_q, co, ci, gamma_cur=gcur, projector="P_plus", tseq=8)
            self.assertTrue(res["ok"], f"Failed {(src_q, snk_q, gcur)}: {res}")
            self.assertEqual(res["n_topologies"], exp_n)
            code = res["code"]
            compile(code, "<baryon_3pt>", "exec")
            # Confirm two-dagger pattern and NO trailing comma tuple bug
            self.assertIn("B.data.conj()", code)
            self.assertIn("prop_seq.data.conj()", code)
            self.assertIn("three_pt_local.get()", code)
            self.assertNotIn("),  # topo", code)

        # P_minus, Cg1, scalar current I4, g2g5, c_gamma=g5
        res_pm = generate_baryon_3pt("u", "d", "b", "u", "d", "c", "c", "b", gamma_cur="I4", projector="P_minus")
        self.assertTrue(res_pm["ok"], res_pm)
        self.assertIn("0.5 * (I4 - Gt)", res_pm["code"])
        self.assertIn("gamma.gamma(0)", res_pm["code"])
        compile(res_pm["code"], "<baryon_3pt_pm>", "exec")

        res_cg1 = generate_baryon_3pt(
            "u", "u", "s", "u", "u", "s", "s", "s", gamma_cur="g2g5",
            diquark_gamma_snk="Cg1", diquark_gamma_src="Cg1"
        )
        self.assertTrue(res_cg1["ok"], res_cg1)
        self.assertIn("Cg1 = cp.asarray(gamma.gamma(11)", res_cg1["code"])
        self.assertIn("-gamma.gamma(13)", res_cg1["code"])
        compile(res_cg1["code"], "<baryon_3pt_cg1>", "exec")

    def test_multi_hadron_2pt_clean_no_cwd_writes_and_fixes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                # 1) Pure two-meson system (needs_tmat=False, non-G5 gamma -> must define GxG5!)
                r_m = generate_multi_hadron_2pt(
                    [
                        {"type": "meson", "flavors": ["u", "d"], "gamma": "g1"},
                        {"type": "meson", "flavors": ["u", "s"], "gamma": "g5"},
                    ],
                    out_name="rho_K",
                )
                self.assertTrue(r_m["ok"], r_m)
                self.assertEqual(r_m["n_topologies"], 2)
                self.assertIn("GxG5 = cp.asarray(gamma.gamma(14)", r_m["code"])
                self.assertIn(".data.conj()", r_m["code"])
                self.assertNotIn("skipping", r_m["code"])
                compile(r_m["code"], "<multi_meson>", "exec")

                # 2) Baryon with Cg1 diquark_gamma + P_minus
                r_b = generate_multi_hadron_2pt(
                    [
                        {"type": "baryon", "flavors": ["u", "u", "s"], "diquark_gamma": "Cg1", "projector": "P_minus"},
                    ],
                    out_name="sigma_minus_parity",
                )
                self.assertTrue(r_b["ok"], r_b)
                self.assertIn("Cg1 = cp.asarray(gamma.gamma(11)", r_b["code"])
                self.assertIn("0.5 * (I4 - Gt)", r_b["code"])
                compile(r_b["code"], "<multi_baryon>", "exec")

                # 3) Zero files written to cwd
                self.assertEqual(list(Path(tmp).iterdir()), [])
            finally:
                os.chdir(old_cwd)

    def test_baryon_2pt_empty_optional_gamma_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate_baryon_2pt("u", "d", "u", diquark_gamma="Cg5", diquark_gamma_src="")
        with self.assertRaises(ValueError):
            generate_baryon_2pt("u", "d", "u", diquark_gamma="Cg5", c_gamma_src="")

    def test_disconnected_flag_returns_structured_unsupported_error(self) -> None:
        r_m2 = generate_meson_2pt("s", "s", gamma_snk="g5", gamma_src="g5", connected_only=False)
        self.assertFalse(r_m2["ok"])
        self.assertEqual(r_m2["error_code"], "unsupported_disconnected_diagrams")

        r_m2v = generate_meson_2pt("s", "s", gamma_snk="vector", gamma_src="vector", connected_only=False)
        self.assertFalse(r_m2v["ok"])
        self.assertEqual(r_m2v["error_code"], "unsupported_disconnected_diagrams")

        # Flavor off-diagonal has NO disconnected diagrams -> ok=True
        r_pi = generate_meson_2pt("u", "d", gamma_snk="g5", gamma_src="g5", connected_only=False)
        self.assertTrue(r_pi["ok"], r_pi)

        r_m3 = generate_meson_3pt("u", "s", "u", "s", "s", "s", connected_only=False)
        self.assertFalse(r_m3["ok"])
        self.assertEqual(r_m3["error_code"], "unsupported_disconnected_diagrams")

        r_b3 = generate_baryon_3pt("u", "d", "u", "u", "d", "u", "d", "d", connected_only=False)
        self.assertFalse(r_b3["ok"])
        self.assertEqual(r_b3["error_code"], "unsupported_disconnected_diagrams")

    def test_injection_empty_source_and_unpaired_spins_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate_meson_3pt("u", "c", "u", "s", "s", "c", tseq="int(8)")

        with self.assertRaises(ValueError):
            generate_baryon_3pt("u", "d", "b", "u", "d", "c", "c", "b", tseq=-2)

        r_mh_nl = generate_multi_hadron_2pt(
            [{"type": "meson", "flavors": ["u", "d"], "gamma": "g5"}],
            out_name="ok\nimport os",
        )
        self.assertFalse(r_mh_nl["ok"])

        r_mh_empty = generate_multi_hadron_2pt(
            [{"type": "meson", "flavors": ["u", "d"], "gamma": "g5"}],
            source_specs=[],
        )
        self.assertFalse(r_mh_empty["ok"])

        # Baryon + antibaryon sink (2 external spins) vs 3 mesons source (0 external spins)
        r_unpaired = generate_multi_hadron_2pt(
            [
                {"type": "baryon", "flavors": ["u", "d", "s"]},
                {"type": "antibaryon", "flavors": ["u", "d", "s"]},
            ],
            source_specs=[
                {"type": "meson", "flavors": ["u", "u"], "gamma": "g5"},
                {"type": "meson", "flavors": ["d", "d"], "gamma": "g5"},
                {"type": "meson", "flavors": ["s", "s"], "gamma": "g5"},
            ],
        )
        self.assertFalse(r_unpaired["ok"])
        self.assertEqual(r_unpaired["error_code"], "unpaired_baryon_spin_indices")

        # Unknown key typo in multi-hadron spec (`projetor` instead of `projector`) MUST be rejected!
        r_typo_key = generate_multi_hadron_2pt(
            [{"type": "baryon", "flavors": ["u", "d", "s"], "projetor": "P_minus"}]
        )
        self.assertFalse(r_typo_key["ok"])
        self.assertIn("projetor", r_typo_key["error"])

        # Accurate disconnected_omitted metadata when connected_only=True prunes s-bar s loop
        r_ss_conn = generate_multi_hadron_2pt(
            [{"type": "meson", "flavors": ["s", "s"], "gamma": "g5"}],
            connected_only=True,
        )
        self.assertTrue(r_ss_conn["ok"], r_ss_conn)
        self.assertEqual(r_ss_conn["n_topologies"], 1)
        self.assertTrue(r_ss_conn["disconnected_omitted"])

    def test_four_baryons_interleaved_no_axis_collision(self) -> None:
        r4 = generate_multi_hadron_2pt(
            [
                {"type": "baryon", "flavors": ["u", "d", "s"]},
                {"type": "baryon", "flavors": ["c", "b", "t"]},
                {"type": "baryon", "flavors": ["u", "d", "s"]},
                {"type": "baryon", "flavors": ["c", "b", "t"]},
            ],
            out_name="four_baryons",
        )
        self.assertTrue(r4["ok"], r4)
        self.assertEqual(r4["n_topologies"], 64)
        self.assertTrue(r4["used_interleaved_labels"])
        compile(r4["code"], "<four_baryons>", "exec")
        # Lattice axes are 0..4; verify NO spin/color axis in any operand collides with 0..4
        for term in r4["sink_terms"]:
            self.assertEqual(term["format"], "interleaved")
            for op_expr, idxs in zip(term["operands"], term["index_tuples"]):
                if ".data" in op_expr:
                    self.assertEqual(list(idxs[:5]), [0, 1, 2, 3, 4])
                    self.assertTrue(all(ix >= 5 for ix in idxs[5:]), f"Axis collision in {op_expr}: {idxs}")
                else:
                    self.assertTrue(all(ix >= 5 for ix in idxs), f"Non-lattice axis collision in {op_expr}: {idxs}")

        # Execute the ACTUAL generated 4-baryon code block on (1, 2, 1, 1, 2, 4, 4, 3, 3) identity propagators
        # -> 2 spatial sites * 48^4 * (2! * 2! wait: 2 identical uds + 2 identical cbt, exact value = 3612672 per t)!
        if np is not None:
            def pyq_g(idx: int):
                return np.asarray(degrand_rossi_matrix(idx), dtype=np.complex128)

            class _FakeGamma:
                @staticmethod
                def gamma(n):
                    return pyq_g(n)

            class _FakeProp:
                def __init__(self, data):
                    self.data = data

            class _ArrWrap(np.ndarray):
                def get(self):
                    return np.asarray(self)

            class _FakeCP:
                complex128 = np.complex128

                @staticmethod
                def asarray(x, dtype=None):
                    return np.asarray(x, dtype=dtype)

                @staticmethod
                def eye(n, dtype=None):
                    return np.eye(n, dtype=dtype)

                @staticmethod
                def zeros(s, dtype=None):
                    return np.zeros(s, dtype=dtype)

                class cuda:
                    class memory:
                        class OutOfMemoryError(Exception):
                            pass

                @staticmethod
                def get_default_memory_pool():
                    class _Pool:
                        def free_all_blocks(self):
                            pass
                    return _Pool()

            class _FakeCore:
                @staticmethod
                def gatherLattice(arr, axes):
                    return arr

            def _interleaved_contract(*args, **kw):
                # Pure-NumPy site-sliced, connected-component evaluator for integer-labeled
                # interleaved contractions (handles >52 total axes cleanly & instantaneously!)
                out_axes = tuple(args[-1])
                ops_and_axes = [(np.asarray(args[i]), tuple(args[i + 1])) for i in range(0, len(args) - 1, 2)]
                lat_shape = None
                for arr, ax in ops_and_axes:
                    if ax[:5] == (0, 1, 2, 3, 4):
                        lat_shape = arr.shape[:5]
                        break
                assert lat_shape is not None and out_axes == (1,)

                # Group operands into connected components on spin/color labels (>=5)
                n_ops = len(ops_and_axes)
                sc_sets = [{ix for ix in ax if ix >= 5} for _, ax in ops_and_axes]
                visited = [False] * n_ops
                comps: list[list[int]] = []
                for start in range(n_ops):
                    if visited[start]:
                        continue
                    stack = [start]
                    visited[start] = True
                    comp: list[int] = []
                    while stack:
                        cur = stack.pop()
                        comp.append(cur)
                        for nxt in range(n_ops):
                            if not visited[nxt] and (sc_sets[cur] & sc_sets[nxt]):
                                visited[nxt] = True
                                stack.append(nxt)
                    comps.append(comp)

                # Precompute minimum-size pairwise contraction helper (avoids NumPy's 52-symbol
                # cap AND avoids huge intermediates on 14-tensor two-baryon exchange components!)
                def _contract_component(tensors_axes: list[tuple[np.ndarray, list[int]]]) -> complex:
                    pool = list(tensors_axes)
                    # Sum any self-repeated indices within a single tensor first
                    for k, (arr, ax) in enumerate(pool):
                        if len(set(ax)) < len(ax):
                            uniq = []
                            for a in ax:
                                if a not in uniq:
                                    uniq.append(a)
                            # Keep axes that also appear elsewhere
                            other = {ix for j, (_, oax) in enumerate(pool) if j != k for ix in oax}
                            keep = [a for a in uniq if a in other]
                            arr = np.einsum(arr, ax, keep)
                            pool[k] = (arr, keep)
                    while len(pool) > 1:
                        # Count global label occurrences across remaining tensors
                        counts: dict[int, int] = {}
                        for _, ax in pool:
                            for a in ax:
                                counts[a] = counts.get(a, 0) + 1
                        best_cost = None
                        best_pair = (0, 1)
                        best_shared: list[int] = []
                        for i in range(len(pool)):
                            ai, axi = pool[i]
                            si = set(axi)
                            for j in range(i + 1, len(pool)):
                                aj, axj = pool[j]
                                shared = [a for a in axi if a in axj]
                                if not shared:
                                    continue
                                # Axes eliminated completely when (i, j) contract:
                                out_size = 1
                                for pos, a in enumerate(axi):
                                    if a not in shared or counts[a] > 2:
                                        out_size *= ai.shape[pos]
                                for pos, a in enumerate(axj):
                                    if a not in shared:
                                        out_size *= aj.shape[pos]
                                cost = (out_size, ai.size + aj.size)
                                if best_cost is None or cost < best_cost:
                                    best_cost = cost
                                    best_pair = (i, j)
                                    best_shared = shared
                        i, j = best_pair
                        aj, axj = pool.pop(j)
                        ai, axi = pool.pop(i)
                        other = {ix for _, oax in pool for ix in oax}
                        out_ax = []
                        for a in axi + axj:
                            if a in other and a not in out_ax:
                                out_ax.append(a)
                        merged_labels = sorted(set(axi) | set(axj))
                        lmap = {old: new for new, old in enumerate(merged_labels)}
                        merged = np.einsum(
                            ai,
                            [lmap[a] for a in axi],
                            aj,
                            [lmap[a] for a in axj],
                            [lmap[a] for a in out_ax],
                        )
                        pool.append((merged, out_ax))
                    arr_f, ax_f = pool[0]
                    if ax_f:
                        lmap = {old: new for new, old in enumerate(sorted(set(ax_f)))}
                        arr_f = np.einsum(arr_f, [lmap[a] for a in ax_f], [])
                    return complex(arr_f)

                out = np.zeros((lat_shape[1],), dtype=np.complex128)
                for w in range(lat_shape[0]):
                    for t in range(lat_shape[1]):
                        for z in range(lat_shape[2]):
                            for y in range(lat_shape[3]):
                                for x in range(lat_shape[4]):
                                    site_val = 1.0 + 0j
                                    for comp in comps:
                                        sub_list = [
                                            (
                                                ops_and_axes[idx][0][w, t, z, y, x]
                                                if ops_and_axes[idx][1][:5] == (0, 1, 2, 3, 4)
                                                else ops_and_axes[idx][0],
                                                list(
                                                    ops_and_axes[idx][1][5:]
                                                    if ops_and_axes[idx][1][:5] == (0, 1, 2, 3, 4)
                                                    else ops_and_axes[idx][1]
                                                ),
                                            )
                                            for idx in comp
                                        ]
                                        site_val *= _contract_component(sub_list)
                                    out[t] += site_val
                return out.view(_ArrWrap)

            eye_prop = np.zeros((1, 2, 1, 1, 2, 4, 4, 3, 3), dtype=np.complex128)
            for s in range(4):
                for c in range(3):
                    eye_prop[:, :, :, :, :, s, s, c, c] = 1.0
            ns4 = {
                "cp": _FakeCP,
                "gamma": _FakeGamma,
                "contract": _interleaved_contract,
                "core": _FakeCore,
                "prop_l": _FakeProp(eye_prop),
                "prop_u": _FakeProp(eye_prop),
                "prop_d": _FakeProp(eye_prop),
                "prop_s": _FakeProp(eye_prop),
                "prop_c": _FakeProp(eye_prop),
                "prop_b": _FakeProp(eye_prop),
                "prop_t": _FakeProp(eye_prop),
            }
            exec(r4["code"], ns4)
            self.assertTrue(
                np.allclose(ns4["two_pt_result"], np.array([3612672.0, 3612672.0], dtype=np.complex128), rtol=1e-12),
                f"4-baryon execution mismatch: got {ns4['two_pt_result']}",
            )

    @unittest.skipIf(np is None, "NumPy not available in this interpreter")
    def test_multi_hadron_two_baryon_grassmann_sign_and_fixed_source_loop(self) -> None:
        def pyq_g(idx: int):
            return np.asarray(degrand_rossi_matrix(idx), dtype=np.complex128)

        class FakeGamma:
            @staticmethod
            def gamma(n):
                return pyq_g(n)

        class FakeProp:
            def __init__(self, data):
                self.data = data

        class ArrWrap(np.ndarray):
            def get(self):
                return np.asarray(self)

        class FakeCP:
            complex128 = np.complex128

            @staticmethod
            def asarray(x, dtype=None):
                return np.asarray(x, dtype=dtype)

            @staticmethod
            def eye(n, dtype=None):
                return np.eye(n, dtype=dtype)

            @staticmethod
            def zeros(s, dtype=None):
                return np.zeros(s, dtype=dtype)

            class cuda:
                class memory:
                    class OutOfMemoryError(Exception):
                        pass

            @staticmethod
            def get_default_memory_pool():
                class _Pool:
                    def free_all_blocks(self):
                        pass
                return _Pool()

        class FakeCore:
            @staticmethod
            def gatherLattice(arr, axes):
                return arr

        def fake_contract(*args, **kw):
            out = np.einsum(*args, optimize=True)
            return out.view(ArrWrap) if isinstance(out, np.ndarray) else out

        # 1) Identity propagators: single baryon uds = +48, two distinguishable baryons uds+cbt = +2304
        eye_prop = np.zeros((1, 1, 1, 1, 1, 4, 4, 3, 3), dtype=np.complex128)
        for s in range(4):
            for c in range(3):
                eye_prop[0, 0, 0, 0, 0, s, s, c, c] = 1.0

        base_ns = {
            "cp": FakeCP,
            "gamma": FakeGamma,
            "contract": fake_contract,
            "core": FakeCore,
            "prop_l": FakeProp(eye_prop),
            "prop_u": FakeProp(eye_prop),
            "prop_d": FakeProp(eye_prop),
            "prop_s": FakeProp(eye_prop),
            "prop_c": FakeProp(eye_prop),
            "prop_b": FakeProp(eye_prop),
            "prop_t": FakeProp(eye_prop),
        }

        r1 = generate_multi_hadron_2pt([{"type": "baryon", "flavors": ["u", "d", "s"]}])
        self.assertTrue(r1["ok"], r1)
        ns1 = dict(base_ns)
        exec(r1["code"], ns1)
        self.assertAlmostEqual(complex(ns1["two_pt_result"][0]), 48.0 + 0j, places=10)

        r2 = generate_multi_hadron_2pt(
            [
                {"type": "baryon", "flavors": ["u", "d", "s"]},
                {"type": "baryon", "flavors": ["c", "b", "t"]},
            ]
        )
        self.assertTrue(r2["ok"], r2)
        ns2 = dict(base_ns)
        exec(r2["code"], ns2)
        self.assertAlmostEqual(
            complex(ns2["two_pt_result"][0]),
            2304.0 + 0j,
            places=10,
            msg="Two-baryon source adjoint must give +2304 (not -2304)",
        )

        # 2) Disconnected source loop: unequal loop values on 2 spatial sites!
        #    S(x,y) = 0 (isolates pure disconnected piece);
        #    L(x0) = 2.0 * G5 / 12, L(x1) = 5.0 * G5 / 12, fixed source L(y) = 3.0 * G5 / 12
        #    Tr[G5 L(x)] = 2.0 at x0, 5.0 at x1; Tr[G5 L(y)] = 3.0 ->
        #    sum_x Tr[G5 L(x)] * Tr[G5 L(y)] = (2.0 + 5.0) * 3.0 = 21.0 (NOT 2^2 + 5^2 = 29!)
        r_ss = generate_multi_hadron_2pt(
            [{"type": "meson", "flavors": ["s", "s"], "gamma": "g5"}],
            connected_only=False,
        )
        self.assertTrue(r_ss["ok"], r_ss)
        self.assertIn("prop_s_y_y", r_ss["requires_loop_inputs"]["source_matrices"])
        self.assertIn("prop_s_x_x", r_ss["requires_loop_inputs"]["sink_fields"])
        self.assertNotIn("prop_s_y_y.data", r_ss["code"])

        G5 = pyq_g(15)
        eye_c = np.eye(3, dtype=np.complex128)
        mat_unit = np.einsum("ab,ij->abij", G5, eye_c) / 12.0  # Tr[G5 @ mat_unit] = 1
        zero_prop = np.zeros((1, 1, 1, 1, 2, 4, 4, 3, 3), dtype=np.complex128)
        loop_x = np.zeros((1, 1, 1, 1, 2, 4, 4, 3, 3), dtype=np.complex128)
        loop_x[0, 0, 0, 0, 0] = 2.0 * mat_unit
        loop_x[0, 0, 0, 0, 1] = 5.0 * mat_unit
        loop_y = 3.0 * mat_unit  # fixed (4, 4, 3, 3) matrix at source site y!

        ns_ss = dict(base_ns)
        ns_ss["prop_s"] = FakeProp(zero_prop)
        ns_ss["prop_s_x_x"] = FakeProp(loop_x)
        ns_ss["prop_s_y_y"] = loop_y
        exec(r_ss["code"], ns_ss)
        # Assert EXACT signed value -21.0 + 0j (not abs, and NOT wrong site-identified -29.0!)
        val_disc = complex(ns_ss["two_pt_result"][0])
        self.assertAlmostEqual(val_disc, -21.0 + 0j, places=10)
        self.assertNotAlmostEqual(val_disc, -29.0 + 0j, places=3)

    @unittest.skipIf(np is None, "NumPy not available in this interpreter")
    def test_numerical_exactness_against_all_benchmark_conventions(self) -> None:
        """Execute generated code on random 4x4x3x3 propagators and match benchmark formulas to 1e-12."""
        rng = np.random.default_rng(12345)

        def rp():
            return rng.normal(size=(1, 1, 1, 1, 1, 4, 4, 3, 3)) + 1j * rng.normal(
                size=(1, 1, 1, 1, 1, 4, 4, 3, 3)
            )

        def pyq_g(idx: int):
            return np.asarray(degrand_rossi_matrix(idx), dtype=np.complex128)

        I4 = pyq_g(0)
        Gx, Gy, Gz, Gt, G5 = pyq_g(1), pyq_g(2), pyq_g(4), pyq_g(8), pyq_g(15)
        Cmat = pyq_g(10)
        Cg5 = pyq_g(5)
        Cg1 = pyq_g(11)
        Tmat = 0.5 * (I4 + Gt)
        eps = np.zeros((3, 3, 3), dtype=np.complex128)
        eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
        eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0

        S_l, S_s, S_c, S_b = rp(), rp(), rp(), rp()
        S_xz = {"l": rp(), "s": rp(), "c": rp(), "b": rp()}

        def g5_dag(S):
            return np.einsum("AB,wtzyxCBab,CD->wtzyxADba", G5, S.conj(), G5)

        class FakeGamma:
            @staticmethod
            def gamma(n):
                return pyq_g(n)

        class FakeProp:
            def __init__(self, data=None):
                self.data = data

        class FakeDirac:
            def __init__(self, S_zx):
                self.S_zx = S_zx

            def useGauge(self, g):
                class _Ctx:
                    def __enter__(self):
                        return None

                    def __exit__(self, *a):
                        return None

                return _Ctx()

        class FakeCore:
            @staticmethod
            def LatticePropagator(info):
                return FakeProp()

            @staticmethod
            def invertPropagator(dirac, src):
                return FakeProp(np.einsum("wtzyxABab,wtzyxBCbc->wtzyxACac", dirac.S_zx, src.data))

            @staticmethod
            def gatherLattice(arr, axes):
                return arr

        class FakeSource:
            @staticmethod
            def sequential12(B, t):
                return B

        class ArrWrap(np.ndarray):
            def get(self):
                return np.asarray(self)

        class FakeCP:
            complex128 = np.complex128

            @staticmethod
            def asarray(x, dtype=None):
                return np.asarray(x, dtype=dtype)

            @staticmethod
            def eye(n, dtype=None):
                return np.eye(n, dtype=dtype)

            @staticmethod
            def zeros(s, dtype=None):
                return np.zeros(s, dtype=dtype)

        def fake_contract(subs, *args, **kw):
            out = np.einsum(subs, *args, optimize=True)
            return out.view(ArrWrap) if isinstance(out, np.ndarray) else out

        base_ns = {
            "cp": FakeCP,
            "gamma": FakeGamma,
            "contract": fake_contract,
            "core": FakeCore,
            "source": FakeSource,
            "latt_info": None,
            "gauge_stout": None,
            "prop_l": FakeProp(S_l),
            "prop_s": FakeProp(S_s),
            "prop_c": FakeProp(S_c),
            "prop_b": FakeProp(S_b),
            "dirac_l": FakeDirac(g5_dag(S_xz["l"])),
            "dirac_s": FakeDirac(g5_dag(S_xz["s"])),
            "dirac_c": FakeDirac(g5_dag(S_xz["c"])),
            "dirac_b": FakeDirac(g5_dag(S_xz["b"])),
        }

        # 1. Meson 2pt: pion & vector rho
        ns = dict(base_ns)
        exec(generate_meson_2pt("u", "d", "gamma5", "gamma5")["code"], ns)
        ref_pi = np.einsum("wtzyxabij,wtzyxabij->t", S_l.conj(), S_l)
        self.assertTrue(np.allclose(ns["c2_local"], ref_pi, rtol=1e-12))

        ns = dict(base_ns)
        exec(generate_meson_2pt("u", "d", "vector", "vector")["code"], ns)
        ref_rho = sum(
            np.einsum("ab,cd,wtzyxadij,wtzyxbcij->t", G5 @ gi, gi @ G5, S_l.conj(), S_l)
            for gi in (Gx, Gy, Gz)
        ) / 3.0
        self.assertTrue(np.allclose(ns["c2_local"], ref_rho, rtol=1e-12))

        # 2. Baryon 2pt: proton & Omega_c0 (asymmetric C@Gx / Gx@C)
        ns = dict(base_ns)
        exec(generate_baryon_2pt("u", "d", "u", "Cg5", projector="P_plus")["code"], ns)
        ref_p = (
            np.einsum("abc,def,AB,EF,DC,wtzyxBEbe,wtzyxCDcd,wtzyxAFaf->t", eps, eps, Cg5, Cg5, Tmat, S_l, S_l, S_l, optimize=True)
            - np.einsum("abc,def,AB,EF,DC,wtzyxBEbe,wtzyxCFcf,wtzyxADad->t", eps, eps, Cg5, Cg5, Tmat, S_l, S_l, S_l, optimize=True)
        )
        self.assertTrue(np.allclose(ns["c2_local"], ref_p, rtol=1e-12))

        ns = dict(base_ns)
        exec(generate_baryon_2pt("s", "s", "c", "Cg1", diquark_gamma_src="g1C", projector="P_plus")["code"], ns)
        ref_oc = (
            np.einsum("abc,def,AB,EF,DC,wtzyxBEbe,wtzyxCDcd,wtzyxAFaf->t", eps, eps, Cg1, Gx @ Cmat, Tmat, S_s, S_c, S_s, optimize=True)
            - np.einsum("abc,def,AB,EF,DC,wtzyxBFbf,wtzyxCDcd,wtzyxAEae->t", eps, eps, Cg1, Gx @ Cmat, Tmat, S_s, S_c, S_s, optimize=True)
        )
        self.assertTrue(np.allclose(ns["c2_local"], ref_oc, rtol=1e-12))

        # 3. Meson 3pt: B- -> K*- (gamma_snk=Gx, gamma_src=G5, gamma_cur=GxG5)
        ns = dict(base_ns)
        exec(generate_meson_3pt("u", "b", "u", "s", "s", "b", "gamma_x", "gamma5", "gamma_x@gamma_5", 8)["code"], ns)
        B_ref = np.einsum("AB,wtzyxBCba,CD->wtzyxADba", G5 @ Gx.conj().T @ G5, S_l, G5 @ G5.conj().T @ G5)
        pseq_ref = np.einsum("wtzyxABab,wtzyxBCbc->wtzyxACac", g5_dag(S_xz["s"]), B_ref)
        ref_m3 = np.einsum("wtzyxABba,BC,wtzyxCAab->t", g5_dag(pseq_ref), Gx @ G5, S_b)
        self.assertTrue(np.allclose(ns["C3_t"], ref_m3, rtol=1e-12))

        # 4. Baryon 3pt: ALL 6 benchmark templates (proton, lambda, lambda->p, xi->lambda, xic->xi, xicc->xic)
        #    verified against exact benchmark/3pt_baryon/standard/benchmark.py formulas!
        b3_templates = [
            (
                ("u", "d", "u"), ("u", "d", "u"), "u", "u", "l", "l",
                -np.einsum("abc,def,AB,EF,DC,wtzyxBEbe,wtzyxAFaf->wtzyxDCdc", eps, eps, Cg5, Cg5, Tmat, S_l, S_l, optimize=True)
                + np.einsum("abc,def,AB,EF,DC,wtzyxBEbe,wtzyxCFcf->wtzyxDAda", eps, eps, Cg5, Cg5, Tmat, S_l, S_l, optimize=True)
                + np.einsum("abc,def,AB,EF,DC,wtzyxBEbe,wtzyxADad->wtzyxFCfc", eps, eps, Cg5, Cg5, Tmat, S_l, S_l, optimize=True)
                - np.einsum("abc,def,AB,EF,DC,wtzyxBEbe,wtzyxCDcd->wtzyxFAfa", eps, eps, Cg5, Cg5, Tmat, S_l, S_l, optimize=True),
            ),
            (
                ("u", "d", "b"), ("u", "d", "c"), "c", "b", "c", "b",
                -np.einsum("abc,def,AB,EF,DC,wtzyxBEbe,wtzyxAFaf->wtzyxDCdc", eps, eps, Cg5, Cg5, Tmat, S_l, S_l, optimize=True),
            ),
            (
                ("u", "d", "b"), ("u", "d", "u"), "u", "b", "l", "b",
                -np.einsum("abc,def,AB,EF,DC,wtzyxBEbe,wtzyxAFaf->wtzyxDCdc", eps, eps, Cg5, Cg5, Tmat, S_l, S_l, optimize=True)
                + np.einsum("abc,def,AB,EF,DC,wtzyxBEbe,wtzyxCFcf->wtzyxDAda", eps, eps, Cg5, Cg5, Tmat, S_l, S_l, optimize=True),
            ),
            (
                ("d", "s", "s"), ("u", "d", "s"), "u", "s", "l", "s",
                -np.einsum("abc,def,AB,EF,DC,wtzyxCEce,wtzyxBFbf->wtzyxDAda", eps, eps, Cg5, Cg5, Tmat, S_s, S_l, optimize=True)
                + np.einsum("abc,def,AB,EF,DC,wtzyxCDcd,wtzyxBFbf->wtzyxEAea", eps, eps, Cg5, Cg5, Tmat, S_s, S_l, optimize=True),
            ),
            (
                ("d", "s", "c"), ("d", "s", "s"), "s", "c", "s", "c",
                -np.einsum("abc,def,AB,EF,DC,wtzyxBEbe,wtzyxAFaf->wtzyxDCdc", eps, eps, Cg5, Cg5, Tmat, S_s, S_l, optimize=True)
                + np.einsum("abc,def,AB,EF,DC,wtzyxCEce,wtzyxAFaf->wtzyxDBdb", eps, eps, Cg5, Cg5, Tmat, S_s, S_l, optimize=True),
            ),
            (
                ("u", "c", "c"), ("u", "s", "c"), "s", "c", "s", "c",
                -np.einsum("abc,def,AB,EF,DC,wtzyxAFaf,wtzyxCDcd->wtzyxEBeb", eps, eps, Cg5, Cg5, Tmat, S_l, S_c, optimize=True)
                + np.einsum("abc,def,AB,EF,DC,wtzyxAFaf,wtzyxCEce->wtzyxDBdb", eps, eps, Cg5, Cg5, Tmat, S_l, S_c, optimize=True),
            ),
        ]
        S_fwd_map = {"l": S_l, "s": S_s, "c": S_c, "b": S_b}
        for src_q, snk_q, co, ci_f, snk_act, src_act, B_bench in b3_templates:
            for gcur_name, G_cur_m in (("gamma_x", Gx), ("gamma_x@gamma_5", Gx @ G5)):
                ns = dict(base_ns)
                exec(generate_baryon_3pt(*src_q, *snk_q, co, ci_f, gcur_name, "P_plus", tseq=8)["code"], ns)
                B_dag_ref = -np.einsum("AB,wtzyxCBji,CD->wtzyxADij", G5, B_bench.conj(), G5)
                pseq_ref = np.einsum("wtzyxABab,wtzyxBCbc->wtzyxACac", g5_dag(S_xz[snk_act]), B_dag_ref)
                ref_b3 = np.einsum("wtzyxijba,jk,wtzyxkiab->t", g5_dag(pseq_ref), G_cur_m, S_fwd_map[src_act])
                self.assertTrue(
                    np.allclose(ns["C3_t"], ref_b3, rtol=1e-12),
                    f"Baryon 3pt mismatch for {src_q}->{snk_q} {gcur_name}",
                )

    @unittest.skipIf(np is None, "NumPy not available in this interpreter")
    def test_numerical_oracle_multirank_nonzero_tsrc_spatial_phase_and_proton_d(self) -> None:
        """Multi-rank (Lt=8, grid=[1,1,1,2]), nonzero t_src=2, t_sink=6, real sequential12,
        real 2-rank gatherLattice, nonconstant spatial Fourier phase, and direct proton d-insertion."""
        rng = np.random.default_rng(202612)
        Lt, Lz, Ly, Lx = 8, 2, 2, 2
        t_src, t_sink = 2, 6
        n_ranks = 2
        lt_local = Lt // n_ranks  # rank 0: t=0..3, rank 1: t=4..7 (t_sink=6 lives ONLY on rank 1!)

        def pyq_g(idx: int):
            return np.asarray(degrand_rossi_matrix(idx), dtype=np.complex128)

        I4, Gx, Gt, G5 = pyq_g(0), pyq_g(1), pyq_g(8), pyq_g(15)
        Cg5 = pyq_g(5)
        Tmat = 0.5 * (I4 + Gt)
        eps = np.zeros((3, 3, 3), dtype=np.complex128)
        eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
        eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0

        # Global propagator fields S(t, z, y, x; s_snk, s_src, c_snk, c_src) from fixed source at t_src=2
        def rand_field():
            return rng.normal(size=(1, Lt, Lz, Ly, Lx, 4, 4, 3, 3)) + 1j * rng.normal(
                size=(1, Lt, Lz, Ly, Lx, 4, 4, 3, 3)
            )

        S_l_global = rand_field()
        S_s_global = rand_field()
        # Full two-point kernel S(x_snk, z_cur) restricted to x_snk at t_sink=6 and z_cur at any (t, z, y, x)
        # Indexed as K[t_cur, z_c, y_c, x_c, z_s, y_s, x_s, A, B, a, b] = S(t_sink, x_s; t_cur, x_c)
        K_snk_to_cur_l = rng.normal(size=(Lt, Lz, Ly, Lx, Lz, Ly, Lx, 4, 4, 3, 3)) + 1j * rng.normal(
            size=(Lt, Lz, Ly, Lx, Lz, Ly, Lx, 4, 4, 3, 3)
        )
        K_snk_to_cur_s = rng.normal(size=(Lt, Lz, Ly, Lx, Lz, Ly, Lx, 4, 4, 3, 3)) + 1j * rng.normal(
            size=(Lt, Lz, Ly, Lx, Lz, Ly, Lx, 4, 4, 3, 3)
        )

        # 1) Genuinely COMPLEX spatial Fourier phase e^{+i p·x} vs e^{-i p·x} executed through
        #    ACTUAL generated meson_2pt code on a 3x3 spatial slice (phase != phase.conj()!)
        phase_complex = np.array(
            [[[np.exp(1j * 2.0 * np.pi * (x / 3.0 + y / 3.0)) for x in range(3)] for y in range(3)] for z in range(2)],
            dtype=np.complex128,
        )
        self.assertFalse(np.allclose(phase_complex, phase_complex.conj()))
        S_3x3 = rng.normal(size=(1, 2, 2, 3, 3, 4, 4, 3, 3)) + 1j * rng.normal(
            size=(1, 2, 2, 3, 3, 4, 4, 3, 3)
        )
        S_3x3_q = rng.normal(size=(1, 2, 2, 3, 3, 4, 4, 3, 3)) + 1j * rng.normal(
            size=(1, 2, 2, 3, 3, 4, 4, 3, 3)
        )
        m2_gen = generate_meson_2pt("u", "s", "gamma5", "gamma5")
        self.assertTrue(m2_gen["ok"])

        class _PProp:
            def __init__(self, d):
                self.data = d

        def _run_m2_with_phase(ph):
            ns_ph = {
                "contract": lambda s, *a, **kw: np.einsum(s, *a, optimize=True),
                "prop_l": _PProp(S_3x3),
                "prop_s": _PProp(S_3x3_q * ph[None, None, :, :, :, None, None, None, None]),
            }
            exec(m2_gen["code"], ns_ph)
            return ns_ph["c2_local"]

        c_pos_p = _run_m2_with_phase(phase_complex)
        c_neg_p = _run_m2_with_phase(phase_complex.conj())
        c_pos_ref = np.einsum(
            "zyx,wtzyxabij,wtzyxabij->t", phase_complex, S_3x3.conj(), S_3x3_q, optimize=True
        )
        self.assertTrue(np.allclose(c_pos_p, c_pos_ref, rtol=1e-12))
        self.assertFalse(np.allclose(c_pos_p, c_neg_p), "Complex phase +p must differ from conjugate -p")

        # 2) Multi-rank distributed sequential inversion + real sequential12(B, t_sink) + gatherLattice
        #    Simulate rank 0 (t=0..3) and rank 1 (t=4..7), where sequential12 zeroes all t != t_sink!
        class FakeGamma:
            @staticmethod
            def gamma(n):
                return pyq_g(n)

        class FakeProp:
            def __init__(self, data=None):
                self.data = data

        class ArrWrap(np.ndarray):
            def get(self):
                return np.asarray(self)

        class FakeCP:
            complex128 = np.complex128

            @staticmethod
            def asarray(x, dtype=None):
                return np.asarray(x, dtype=dtype)

            @staticmethod
            def eye(n, dtype=None):
                return np.eye(n, dtype=dtype)

            @staticmethod
            def zeros(s, dtype=None):
                return np.zeros(s, dtype=dtype)

        def fake_contract(subs, *args, **kw):
            out = np.einsum(subs, *args, optimize=True)
            return out.view(ArrWrap) if isinstance(out, np.ndarray) else out

        def _g5_dag_4433(M):
            return np.einsum("AB,...CBab,CD->...ADba", G5, M.conj(), G5)

        def run_distributed_3pt(code: str) -> np.ndarray:
            # First pass on both ranks to construct distributed B(x), apply real sequential12(B, t_sink)
            # (selecting ONLY global t == t_sink, which is non-zero ONLY on rank 1!), invert globally,
            # distribute prop_seq back to ranks 0 and 1, contract locally, and gatherLattice across ranks!
            rank_B_seq = [None, None]
            rank_local_c3 = [None, None]

            # Build global sequential source across both ranks by running up to sequential12 via mock
            B_global_holder: dict[str, np.ndarray] = {}

            class _SeqDirac:
                def __init__(self, K_field):
                    self.K = K_field

                def useGauge(self, g):
                    class _Ctx:
                        def __enter__(self):
                            return None

                        def __exit__(self, *a):
                            return None

                    return _Ctx()

            # Compute global sequential source B_global[t_sink] from both ranks' B.data
            # Note: B(x) depends only on local prop_l/prop_s at x, so rank r computes B_local for its t-slice.
            # We execute the generated snippet ONCE per rank with a shared barrier buffer for invertPropagator
            # and gatherLattice!
            seq_src_by_rank: list[np.ndarray | None] = [None, None]

            def _exec_phase(rank: int, K_map: dict[str, np.ndarray], gathered_sink: dict[int, np.ndarray]) -> np.ndarray:
                t0, t1 = rank * lt_local, (rank + 1) * lt_local

                class _Source:
                    @staticmethod
                    def sequential12(B_prop, t_sel: int):
                        # Real PyQUDA sequential12: select ONLY global timeslice t_sel!
                        out = np.zeros_like(B_prop.data)
                        if t0 <= t_sel < t1:
                            out[:, t_sel - t0] = B_prop.data[:, t_sel - t0]
                        return FakeProp(out)

                class _Core:
                    @staticmethod
                    def LatticePropagator(info):
                        return FakeProp()

                    @staticmethod
                    def invertPropagator(dirac, src_prop):
                        # Collect full t_sink spatial slice (non-zero on rank holding t_sink)
                        if "global_B_tsink" not in B_global_holder:
                            # Compute directly on the rank owning t_sink (rank 1)
                            B_global_holder["global_B_tsink"] = src_prop.data[0, t_sink - t0]
                        B_tsink = B_global_holder["global_B_tsink"]  # (Lz, Ly, Lx, 4, 4, 3, 3)
                        # D^{-1}(z; x_snk) = g5 S(x_snk; z)^dag g5 applied to B(x_snk) summed over spatial x_snk at t_sink
                        K_dag = _g5_dag_4433(dirac.K[t0:t1])  # (lt_local, Lz, Ly, Lx, Lz, Ly, Lx, 4, 4, 3, 3)
                        prop_seq_local = np.einsum(
                            "tzyxZYXABab,ZYXBCbc->tzyxACac",
                            K_dag,
                            B_tsink,
                            optimize=True,
                        )[None, ...]
                        return FakeProp(prop_seq_local)

                    @staticmethod
                    def gatherLattice(arr, axes):
                        gathered_sink[rank] = np.asarray(arr)
                        if len(gathered_sink) == n_ranks:
                            return np.concatenate([gathered_sink[0], gathered_sink[1]], axis=0)
                        return np.asarray(arr)

                ns = {
                    "cp": FakeCP,
                    "gamma": FakeGamma,
                    "contract": fake_contract,
                    "core": _Core,
                    "source": _Source,
                    "latt_info": None,
                    "gauge_stout": None,
                    "prop_l": FakeProp(S_l_global[:, t0:t1]),
                    "prop_s": FakeProp(S_s_global[:, t0:t1]),
                    "dirac_l": _SeqDirac(K_map["l"]),
                    "dirac_s": _SeqDirac(K_map["s"]),
                }
                exec(code, ns)
                return ns["C3_t"]

            gathered: dict[int, np.ndarray] = {}
            K_map = {"l": K_snk_to_cur_l, "s": K_snk_to_cur_s}
            # Run rank 1 first so it populates B_global_holder["global_B_tsink"] at t_sink=6,
            # then rank 0 (which has zero sequential source!) verifies rank 0 STILL gets the right
            # prop_seq(z) from the global inversion of t_sink=6 and gathers into the full Lt=8 C3_t!
            _exec_phase(1, K_map, gathered)
            c3_full = _exec_phase(0, K_map, gathered)
            self.assertEqual(c3_full.shape, (Lt,))
            return c3_full

        # Test A: Meson 3pt K -> pi (s -> d, u spectator) at nonzero t_src=2, t_sink=6 across 2 ranks!
        res_m3 = generate_meson_3pt("u", "s", "u", "d", "d", "s", gamma_snk="g5", gamma_src="g5", gamma_cur="g1", tseq=t_sink)
        self.assertTrue(res_m3["ok"], res_m3)
        c3_m_dist = run_distributed_3pt(res_m3["code"])
        # Independent exact formula: sum_{x at t_sink, z at t} Tr[S_u(x;y)^dag G5 S_d(x;z) Gx S_s(z;y) G5]
        # Note: Tr[S_u(x;y)^dag G5 S_d(x;z) Gx S_s(z;y) G5] = Tr[(g5 S_u(x;y) g5)^dag ...]:
        # Let's evaluate directly from quark propagators!
        # <pi(x) J_x(z) K^dag(y)> = Tr[S_u(x,y)^dag (G5 G5) S_d(x,z) Gx S_s(z,y) (G5 G5)] = Tr[S_u(x,y)^dag S_d(x,z) Gx S_s(z,y)]
        S_u_tsink = S_l_global[0, t_sink]  # (Lz, Ly, Lx, 4, 4, 3, 3)
        c3_m_exact = np.einsum(
            "ZYXBAba,tzyxZYXBCbc,CD,tzyxDAca->t",
            S_u_tsink.conj(),
            K_snk_to_cur_l,
            Gx,
            S_s_global[0],
            optimize=True,
        )
        self.assertTrue(np.allclose(c3_m_dist, c3_m_exact, rtol=1e-12), "Multi-rank meson 3pt mismatch")

        # Test B: Direct proton d-insertion (u, d, u -> u, d, u; current bar(d) Gx d; 2 connected terms!)
        res_pd = generate_baryon_3pt("u", "d", "u", "u", "d", "u", "d", "d", gamma_cur="gamma_x", projector="P_plus", tseq=t_sink)
        self.assertTrue(res_pd["ok"], res_pd)
        self.assertEqual(res_pd["n_topologies"], 2, "Proton d-insertion must have exactly 2 connected terms")
        c3_pd_dist = run_distributed_3pt(res_pd["code"])

        # Independent exact proton d-insertion by replacing the active d-propagator S_d(x; y) in the
        # 2-term proton 2pt correlator with M_d(x; t_cur, y) = sum_{z_vec} S_d(x; t_cur, z_vec) Gx S_d(t_cur, z_vec; y)!
        M_d_t = np.einsum(
            "tzyxZYXABab,BC,tzyxCDbd->tZYXADad",
            K_snk_to_cur_l,
            Gx,
            S_l_global[0],
            optimize=True,
        )
        S_u_ts = S_l_global[0, t_sink]
        # Proton 2pt with S_u, S_d, S_u:
        #   Term 1 (direct u):   +eps_abc eps_def (Cg5)_AB (Cg5)_EF (Tmat)_DC S_u(B,E;b,e) S_d(A,F;a,f)? Wait:
        #   Recall proton operator: eps_abc (u_a^T Cg5 d_b) u_c -> quark_a=u, quark_b=d, quark_c=u!
        #   So S_d ALWAYS connects index B (sink diquark 2nd quark, color b) to E (src diquark 2nd quark, color e)!
        c3_pd_exact = (
            np.einsum(
                "abc,def,AB,EF,DC,tZYXBEbe,ZYXCDcd,ZYXAFaf->t",
                eps, eps, Cg5, Cg5, Tmat, M_d_t, S_u_ts, S_u_ts, optimize=True
            )
            - np.einsum(
                "abc,def,AB,EF,DC,tZYXBEbe,ZYXCFcf,ZYXADad->t",
                eps, eps, Cg5, Cg5, Tmat, M_d_t, S_u_ts, S_u_ts, optimize=True
            )
        )
        self.assertTrue(
            np.allclose(c3_pd_dist, c3_pd_exact, rtol=1e-12),
            f"Multi-rank proton d-insertion mismatch: max diff = {np.max(np.abs(c3_pd_dist - c3_pd_exact))}",
        )


# ===========================================================================
# 4. Ensemble Presets, Slurm Reconciliation, and LIME Header Probe
# ===========================================================================


class TestPresetsSlurmLime(unittest.TestCase):
    def test_ensemble_presets_and_sea_mass_warning(self) -> None:
        listing = get_ensemble_preset()
        self.assertTrue(listing["ok"])
        self.assertIn("C24P29", listing["presets"])
        self.assertEqual(len(listing["presets"]), 7)

        c24 = get_ensemble_preset("C24P29")
        self.assertTrue(c24["ok"])
        self.assertAlmostEqual(c24["quark_mass"]["light"], -0.2770)
        self.assertAlmostEqual(c24["quark_mass"]["strange"], -0.2356)
        self.assertAlmostEqual(c24["quark_mass"]["charm"], 0.4159)
        self.assertAlmostEqual(c24["quark_mass"]["bottom"], 1.5)
        self.assertEqual(c24["recommended_tolerances"]["charm"], 1.0e-14)
        self.assertEqual(c24["recommended_tolerances"]["bottom"], 1.0e-14)
        self.assertEqual(c24["recommended_tolerances"]["light"], 1.0e-10)
        self.assertEqual(c24["stout_smearing_default"], {"n_step": 1, "rho": 0.125, "n_dim": 4})
        self.assertTrue(any("-0.2400" in w and "-0.2356" in w for w in c24["warnings"]))

        missing = get_ensemble_preset("NO_SUCH_ENSEMBLE")
        self.assertFalse(missing["ok"])

    def test_preset_temporal_bc_and_strict_schema_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_yaml = Path(tmp) / "custom_presets.yaml"
            p_yaml.write_text(
                "OK_ANTIPER:\n"
                "  dimensions: [16, 16, 16, 32]\n"
                "  process_grid: [1, 1, 1, 4]\n"
                "  boundary_conditions:\n"
                "    temporal: antiperiodic\n"
                "  quark_mass:\n"
                "    light: -0.25\n"
                "OK_PER:\n"
                "  dimensions: [16, 16, 16, 32]\n"
                "  process_grid: [1, 1, 1, 4]\n"
                "  boundary_conditions:\n"
                "    temporal: periodic\n"
                "  quark_mass:\n"
                "    light: -0.25\n"
                "BAD_TYPO:\n"
                "  dimensions: [16, 16, 16, 32]\n"
                "  process_grid: [1, 1, 1, 4]\n"
                "  boundary_conditions:\n"
                "    temporal: anti_perio_typo\n"
                "  quark_mass:\n"
                "    light: -0.25\n"
                "BAD_MASS:\n"
                "  dimensions: [16, 16, 16, 32]\n"
                "  process_grid: [1, 1, 1, 4]\n"
                "  quark_mass:\n"
                "    light: 2026-01-01\n"
                "BAD_GRID:\n"
                "  dimensions: [24, 24, 24, 72]\n"
                "  process_grid: [5, 1, 1, 1]\n"
                "  quark_mass:\n"
                "    light: -0.25\n"
                "BAD_ODD_LX:\n"
                "  dimensions: [24, 24, 24, 72]\n"
                "  process_grid: [8, 1, 1, 1]\n"
                "  quark_mass:\n"
                "    light: -0.25\n",
                encoding="utf-8",
            )
            r_ap = get_ensemble_preset("OK_ANTIPER", presets_path=str(p_yaml))
            self.assertTrue(r_ap["ok"], r_ap)
            self.assertEqual(r_ap["t_boundary"], -1)

            r_p = get_ensemble_preset("OK_PER", presets_path=str(p_yaml))
            self.assertTrue(r_p["ok"], r_p)
            self.assertEqual(r_p["t_boundary"], 1)

            r_typo = get_ensemble_preset("BAD_TYPO", presets_path=str(p_yaml))
            self.assertFalse(r_typo["ok"])

            r_mass = get_ensemble_preset("BAD_MASS", presets_path=str(p_yaml))
            self.assertFalse(r_mass["ok"])

            r_grid = get_ensemble_preset("BAD_GRID", presets_path=str(p_yaml))
            self.assertFalse(r_grid["ok"])

            # Odd local Lx = 24 // 8 = 3 breaks checkerboard Lx//2
            r_odd = get_ensemble_preset("BAD_ODD_LX", presets_path=str(p_yaml))
            self.assertFalse(r_odd["ok"])
            self.assertIn("odd local Lx", r_odd["error"])

            # Nonexistent explicit cluster_config_path MUST fail (not silently succeed!)
            r_no_cfg = get_ensemble_preset("C24P29", cluster_config_path=str(Path(tmp) / "does_not_exist.yaml"))
            self.assertFalse(r_no_cfg["ok"])

            # Relative env override resolves against workspace_root (not process cwd!)
            old_env_p = os.environ.get("LQCD_ENSEMBLE_PRESETS")
            os.environ["LQCD_ENSEMBLE_PRESETS"] = "custom_presets.yaml"
            try:
                r_rel_env = get_ensemble_preset("OK_PER", workspace_root=str(tmp))
                self.assertTrue(r_rel_env["ok"], r_rel_env)
                self.assertEqual(r_rel_env["t_boundary"], 1)
            finally:
                if old_env_p is None:
                    os.environ.pop("LQCD_ENSEMBLE_PRESETS", None)
                else:
                    os.environ["LQCD_ENSEMBLE_PRESETS"] = old_env_p

            # Python API parity with MCP: relative workspace_root="." MUST be rejected everywhere!
            self.assertFalse(get_ensemble_preset("C24P29", workspace_root=".")["ok"])
            self.assertFalse(render_slurm_script(preset="C24P29", workspace_root=".")["ok"])
            self.assertFalse(probe_gauge_header("foo.lime", workspace_root=".")["ok"])
            self.assertFalse(verify_lqcd_script(main_program="x = 1\n", workspace_root=".")["ok"])

    def test_slurm_mpi_reconciliation_all_ensembles_and_custom_grid(self) -> None:
        expected_alloc = {
            "C24P29": (4, 1, 4),
            "F32P30": (8, 2, 4),
            "C32P23": (8, 2, 4),
            "F32P21": (8, 2, 4),
            "G36P29": (12, 3, 4),
            "C48P14": (16, 4, 4),
            "H48P32": (24, 6, 4),
        }
        for preset, (exp_mpi, exp_nodes, exp_tpn) in expected_alloc.items():
            res = render_slurm_script(preset=preset, mode="test", job_name=f"test_{preset}")
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["mpi_num"], exp_mpi)
            self.assertEqual(res["nodes"], exp_nodes)
            self.assertEqual(res["ntasks_per_node"], exp_tpn)
            self.assertEqual(res["nodes"] * res["ntasks_per_node"], res["mpi_num"])
            self.assertIn(f"#SBATCH --nodes={exp_nodes}", res["script"])
            self.assertIn(f"#SBATCH -n {exp_mpi}", res["script"])
            self.assertIn(f"#SBATCH --ntasks-per-node={exp_tpn}", res["script"])
            self.assertIn(f"mpirun -n {exp_mpi} python3 main.py", res["script"])
            # Validate rendered script passes static_check including bash -n
            chk = verify_lqcd_script(test_submit_script=res["script"], ensemble_preset=preset)
            self.assertTrue(chk["ok"], f"Slurm static check failed for {preset}: {chk['errors']}")

        # Non-multiple custom grid (6 ranks with max 4/node -> 2 nodes x 3 tasks/node)
        res6 = render_slurm_script(preset="C24P29", process_grid=[1, 1, 2, 3], mode="full", array="10000-10100:50")
        self.assertTrue(res6["ok"], res6)
        self.assertEqual((res6["nodes"], res6["ntasks_per_node"], res6["mpi_num"]), (2, 3, 6))
        self.assertIn("#SBATCH --array=10000-10100:50", res6["script"])
        self.assertIn("${SLURM_ARRAY_TASK_ID}", res6["script"])

        # Externalized cluster config override via LQCD_CLUSTER_CONFIG env var
        with tempfile.TemporaryDirectory() as tmp:
            custom_cfg = Path(tmp) / "custom_cluster.yaml"
            custom_cfg.write_text(
                "slurm:\n"
                "  partition: gpu_a100\n"
                "  nodes: 1\n"
                "  ntasks_per_node: 8\n"
                "  gres: gpu:a100:8\n"
                "runtime:\n"
                "  launch_mpi: srun\n"
                "  launch_python: python3\n"
                "  resource_path: /scratch/cache\n",
                encoding="utf-8",
            )
            old_env = os.environ.get("LQCD_CLUSTER_CONFIG")
            os.environ["LQCD_CLUSTER_CONFIG"] = str(custom_cfg)
            try:
                r_env = render_slurm_script(preset="F32P30", mode="test")
                self.assertTrue(r_env["ok"], r_env)
                self.assertEqual((r_env["nodes"], r_env["ntasks_per_node"], r_env["mpi_num"]), (1, 8, 8))
                self.assertIn("#SBATCH -p gpu_a100", r_env["script"])
                self.assertIn("#SBATCH --gres=gpu:a100:8", r_env["script"])
                self.assertIn("srun -n 8 python3 main.py /scratch/cache", r_env["script"])
            finally:
                if old_env is None:
                    os.environ.pop("LQCD_CLUSTER_CONFIG", None)
                else:
                    os.environ["LQCD_CLUSTER_CONFIG"] = old_env

    def test_slurm_strict_grid_gpu_cap_quoting_and_output_dir(self) -> None:
        # 1) Non-dividing [5, 1, 1, 1] AND odd-checkerboard [8, 1, 1, 1] (local Lx=3) MUST fail;
        #    valid custom override [1, 1, 1, 2] MUST succeed AND pass verify_lqcd_script!
        r_bad_div = render_slurm_script(preset="C24P29", process_grid=[5, 1, 1, 1])
        self.assertFalse(r_bad_div["ok"])
        self.assertIn("24 % 5", r_bad_div["error"])

        r_odd_lx = render_slurm_script(preset="C24P29", process_grid=[8, 1, 1, 1])
        self.assertFalse(r_odd_lx["ok"])
        self.assertIn("odd local Lx", r_odd_lx["error"])

        r_ov2 = render_slurm_script(preset="C24P29", process_grid=[1, 1, 1, 2])
        self.assertTrue(r_ov2["ok"], r_ov2)
        self.assertEqual((r_ov2["nodes"], r_ov2["ntasks_per_node"], r_ov2["mpi_num"]), (1, 2, 2))
        chk_ov2 = verify_lqcd_script(test_submit_script=r_ov2["script"], ensemble_preset="C24P29")
        self.assertTrue(chk_ov2["ok"], f"Valid custom grid override [1,1,1,2] must verify cleanly: {chk_ov2['errors']}")

        # 2) Per-node GPU capacity cap: ntasks_per_node=4 with gres=gpu:2 -> 2 nodes x 2 tasks/node (NEVER gpu:4!)
        with tempfile.TemporaryDirectory() as tmp:
            gpu2_cfg = Path(tmp) / "gpu2.yaml"
            gpu2_cfg.write_text(
                "slurm:\n"
                "  partition: gpu_2\n"
                "  ntasks_per_node: 4\n"
                "  gres: gpu:2\n"
                "  exclusive: no\n"
                "runtime:\n"
                "  launch_mpi: srun\n"
                "  launch_python: python3\n",
                encoding="utf-8",
            )
            r_gpu2 = render_slurm_script(preset="C24P29", cluster_config_path=str(gpu2_cfg))
            self.assertTrue(r_gpu2["ok"], r_gpu2)
            self.assertEqual((r_gpu2["nodes"], r_gpu2["ntasks_per_node"], r_gpu2["mpi_num"]), (2, 2, 4))
            self.assertEqual(r_gpu2["gres"], "gpu:2")
            self.assertNotIn("--exclusive", r_gpu2["script"])

            # Non-boolean quoted exclusive: "no" MUST fail strict bool check
            bad_bool_cfg = Path(tmp) / "bad_bool.yaml"
            bad_bool_cfg.write_text("slurm:\n  exclusive: 'no'\n", encoding="utf-8")
            r_bad_bool = render_slurm_script(preset="C24P29", cluster_config_path=str(bad_bool_cfg))
            self.assertFalse(r_bad_bool["ok"])

        # 3) CR/LF injection (including trailing newline!) rejected in job_name, array, program, output_dir
        for kwargs in (
            {"job_name": "ok\n#SBATCH -p evil"},
            {"job_name": "abc\n"},
            {"array": "1-2\nrm -rf /"},
            {"program": "main.py\necho hacked"},
            {"output_dir": "runs\n/tmp"},
        ):
            r_inj = render_slurm_script(preset="C24P29", **kwargs)  # type: ignore[arg-type]
            self.assertFalse(r_inj["ok"], f"Should reject newline injection for {kwargs}")

        # 4) Quoted spaces in program & args, ~/a\b backslash quoting, and output_dir with spaces
        r_q = render_slurm_script(
            preset="C24P29",
            program="my prog.py",
            args=["one arg", r"~/a\b", "two"],
        )
        self.assertTrue(r_q["ok"], r_q)
        toks = shlex.split(r_q["launch_command"])
        self.assertEqual(toks[-4:], ["my prog.py", "one arg", r"$HOME/a\b", "two"])
        self.assertIn('"$HOME/"' + "'a\\b'", r_q["launch_command"])
        chk_q = verify_lqcd_script(test_submit_script=r_q["script"], ensemble_preset="C24P29")
        self.assertTrue(chk_q["ok"], chk_q["errors"])

        r_od_sp = render_slurm_script(preset="C24P29", output_dir="runs/a b")
        self.assertTrue(r_od_sp["ok"], r_od_sp)
        self.assertIn("#SBATCH --output='runs/a b/test_%j.out'", r_od_sp["script"])
        self.assertIn("#SBATCH --error='runs/a b/test_%j.err'", r_od_sp["script"])
        chk_od_sp = verify_lqcd_script(test_submit_script=r_od_sp["script"], ensemble_preset="C24P29")
        self.assertTrue(chk_od_sp["ok"], chk_od_sp["errors"])

        # 5) output_dir="runs/a": preflight mkdir -p, NO in-job mkdir -p, SUBMIT_DIR program resolution
        r_od = render_slurm_script(preset="C24P29", output_dir="runs/a")
        self.assertTrue(r_od["ok"], r_od)
        self.assertEqual(r_od["preflight_commands"], ["mkdir -p runs/a"])
        self.assertNotIn("mkdir -p", r_od["script"])
        self.assertIn('SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"', r_od["script"])
        self.assertIn('"${SUBMIT_DIR}/"main.py', r_od["script"])
        chk_od = verify_lqcd_script(test_submit_script=r_od["script"], ensemble_preset="C24P29")
        self.assertTrue(chk_od["ok"], chk_od["errors"])

    def test_probe_gauge_header_ildg_and_chroma_qio(self) -> None:
        def _lime_record(rec_type: str, payload: bytes) -> bytes:
            type_b = rec_type.encode("ascii").ljust(128, b"\x00")[:128]
            hdr = struct.pack(">IHHQ128s", 0x456789AB, 1, 0, len(payload), type_b)
            pad = b"\x00" * ((-len(payload)) % 8)
            return hdr + payload + pad

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Chroma QIO / SciDAC header + large binary payload (>100 KB)
            qio_path = Path(tmp) / "test_qio.lime"
            xml_qio = b"<scidacFile><dims>24 24 24 72</dims></scidacFile>"
            qio_path.write_bytes(
                _lime_record("scidac-private-file-xml", xml_qio)
                + _lime_record("scidac-binary-data", b"\x00" * 100_000)
            )
            r_qio = probe_gauge_header(str(qio_path))
            self.assertTrue(r_qio["ok"], r_qio)
            self.assertEqual(r_qio["container"], "lime")
            self.assertEqual(r_qio["format"], "chroma_qio")
            self.assertEqual(r_qio["geometry"], [24, 24, 24, 72])

            # 2) ILDG header
            ildg_path = Path(tmp) / "test_ildg.lime"
            xml_ildg = b"<ildgFormat><lx>32</lx><ly>32</ly><lz>32</lz><lt>96</lt></ildgFormat>"
            ildg_path.write_bytes(_lime_record("ildg-format", xml_ildg))
            r_ildg = probe_gauge_header(str(ildg_path))
            self.assertTrue(r_ildg["ok"], r_ildg)
            self.assertEqual(r_ildg["format"], "ildg")
            self.assertEqual(r_ildg["geometry"], [32, 32, 32, 96])

            # 3) Invalid magic & missing file
            bad_path = Path(tmp) / "not_lime.bin"
            bad_path.write_bytes(b"\x00" * 200)
            self.assertFalse(probe_gauge_header(str(bad_path))["ok"])
            self.assertFalse(probe_gauge_header(str(Path(tmp) / "missing.lime"))["ok"])

            # 4) Truncated record (144-byte header declaring 300-byte payload, 0 bytes payload)
            trunc_rec = Path(tmp) / "trunc_rec.lime"
            hdr_300 = struct.pack(
                ">IHHQ128s", 0x456789AB, 1, 0, 300, b"ildg-format".ljust(128, b"\x00")
            )
            trunc_rec.write_bytes(hdr_300)
            r_tr = probe_gauge_header(str(trunc_rec))
            self.assertFalse(r_tr["ok"])
            self.assertEqual(r_tr["error_code"], "truncated_lime_record")

            # 5) Truncated partial header (<144 bytes)
            trunc_hdr = Path(tmp) / "trunc_hdr.lime"
            trunc_hdr.write_bytes(hdr_300[:50])
            r_th = probe_gauge_header(str(trunc_hdr))
            self.assertFalse(r_th["ok"])
            self.assertEqual(r_th["error_code"], "truncated_lime_header")

            # 6) Unknown valid LIME record & 'not-ildg' substring decoy -> format="unknown", recommended_reader=None
            for rec_name in ("custom-unknown-record", "not-ildg"):
                unk_path = Path(tmp) / f"{rec_name}.lime"
                unk_path.write_bytes(_lime_record(rec_name, b"hello"))
                r_unk = probe_gauge_header(str(unk_path))
                self.assertTrue(r_unk["ok"], r_unk)
                self.assertEqual(r_unk["format"], "unknown")
                self.assertIsNone(r_unk["recommended_reader"])

            # 7) Metadata-first LIME file: valid ildg-format followed by truncated ildg-binary-data MUST fail!
            meta_trunc = Path(tmp) / "meta_then_trunc.lime"
            bin_hdr_missing = struct.pack(
                ">IHHQ128s", 0x456789AB, 1, 0, 65536, b"ildg-binary-data".ljust(128, b"\x00")
            )
            meta_trunc.write_bytes(_lime_record("ildg-format", xml_ildg) + bin_hdr_missing)
            r_mt = probe_gauge_header(str(meta_trunc))
            self.assertFalse(r_mt["ok"], "Truncated ildg-binary-data after valid ildg-format must fail")
            self.assertEqual(r_mt["error_code"], "truncated_lime_record")

            # 8) Truncation BEYOND max_records=64: 1 ildg-format + 63 dummy + 65th truncated ildg-binary-data MUST fail!
            over64_trunc = Path(tmp) / "over64_trunc.lime"
            dummy_recs = b"".join(_lime_record("custom-pad", b"x") for _ in range(63))
            over64_trunc.write_bytes(_lime_record("ildg-format", xml_ildg) + dummy_recs + bin_hdr_missing)
            r_65_bad = probe_gauge_header(str(over64_trunc))
            self.assertFalse(r_65_bad["ok"], "Truncated 65th LIME record beyond max_records=64 must fail")
            self.assertEqual(r_65_bad["error_code"], "truncated_lime_record")

            # 9) Valid 70-record LIME file succeeds, reports total_records=70, and caps preview list at max_records=64
            over64_ok = Path(tmp) / "over64_ok.lime"
            dummy_69 = b"".join(_lime_record("custom-pad", b"x") for _ in range(69))
            over64_ok.write_bytes(_lime_record("ildg-format", xml_ildg) + dummy_69)
            r_70_ok = probe_gauge_header(str(over64_ok))
            self.assertTrue(r_70_ok["ok"], r_70_ok)
            self.assertEqual(r_70_ok["total_records"], 70)
            self.assertEqual(len(r_70_ok["records"]), 64)
            self.assertEqual(r_70_ok["geometry"], [32, 32, 32, 96])


# ===========================================================================
# 5. Upgraded Static Checker (Positive Benchmark & Negative Regression Tests)
# ===========================================================================


class TestStaticCheck(unittest.TestCase):
    def test_all_5_official_benchmark_scripts_pass_zero_errors(self) -> None:
        for cat in ("2pt_local", "2pt_nonlocal", "wilson_loop", "3pt_meson", "3pt_baryon"):
            main_py = (REPO_ROOT / "benchmark" / cat / "standard" / "benchmark.py").read_text(encoding="utf-8")
            sub_sh = (REPO_ROOT / "benchmark" / cat / "standard" / "submit.sh").read_text(encoding="utf-8")
            rep = verify_lqcd_script(
                main_program=main_py,
                test_submit_script=sub_sh,
                task_type=cat,
                ensemble_preset="C24P29",
            )
            self.assertTrue(rep["ok"], f"Official benchmark {cat} failed static check: {rep['errors']}")

    def test_function_and_class_body_recursion_catches_bugs(self) -> None:
        src = (
            "def compute():\n"
            "    return undefined_MPI_var.COMM_WORLD\n"
            "class Helper:\n"
            "    def run(self):\n"
            "        x = None\n"
            "        return x.shape\n"
        )
        rep = verify_lqcd_script(main_program=src)
        self.assertFalse(rep["ok"])
        joined = "\n".join(rep["main_errors"])
        self.assertIn("undefined_MPI_var", joined)
        self.assertIn("known to be None", joined)

    def test_catches_all_historical_pyquda_and_domain_bugs(self) -> None:
        # 1. pycontract circular import + wrong X import
        rep = verify_lqcd_script(
            main_program="from pyquda_plugins import pycontract\nfrom pyquda_utils import X\n"
        )
        self.assertFalse(rep["ok"])
        joined = "\n".join(rep["main_errors"])
        self.assertIn("pycontract", joined)
        self.assertIn("pyquda_utils.core", joined)

        # 2. gamma.gamma(3) in spatial vector list
        rep = verify_lqcd_script(
            main_program=(
                "from pyquda_utils import gamma\n"
                "vec = [gamma.gamma(1), gamma.gamma(2), gamma.gamma(3)]\n"
            )
        )
        self.assertFalse(rep["ok"])
        self.assertTrue(any("gamma.gamma(3)" in e for e in rep["main_errors"]))

        # 3. Raw CuPy passed to gatherLattice & arrayAsNumpy missing backend
        rep = verify_lqcd_script(
            main_program=(
                "import cupy as cp\n"
                "from opt_einsum import contract\n"
                "from pyquda_comm import array\n"
                "from pyquda_utils import core\n"
                "x = cp.zeros((18,), dtype=cp.complex128)\n"
                "y = core.gatherLattice(x, [0, -1, -1, -1])\n"
                "z = array.arrayAsNumpy(x)\n"
            )
        )
        self.assertFalse(rep["ok"])
        joined = "\n".join(rep["main_errors"])
        self.assertIn("CuPy GPU array", joined)
        self.assertIn("backend='cupy'", joined)

        # 4. inv_param.true_res scalar comparison
        rep = verify_lqcd_script(
            main_program=(
                "import numpy as np\n"
                "def chk(inv_param):\n"
                "    tr = getattr(inv_param, 'true_res', None)\n"
                "    if tr is not None and (not np.isfinite(tr) or tr > 1e-8):\n"
                "        raise RuntimeError('bad')\n"
            )
        )
        self.assertFalse(rep["ok"])
        self.assertTrue(any("true_res" in e for e in rep["main_errors"]))

        # 5. Global latt_size[3] used in local GPU cp.zeros
        rep = verify_lqcd_script(
            main_program=(
                "import cupy as cp\n"
                "latt_size = [24, 24, 24, 72]\n"
                "grid_size = [1, 1, 1, 4]\n"
                "arr = cp.zeros((latt_size[3],), dtype=cp.complex128)\n"
            )
        )
        self.assertFalse(rep["ok"])
        self.assertTrue(any("latt_size[3]" in e for e in rep["main_errors"]))

        # 6. C24P29 sea mass -0.2400 instead of valence -0.2356
        rep = verify_lqcd_script(
            main_program="latt_size = [24, 24, 24, 72]\nm_s = -0.2400\n",
            ensemble_preset="C24P29",
        )
        self.assertFalse(rep["ok"])
        self.assertTrue(any("-0.2356" in e for e in rep["main_errors"]))

        # 7. Meson 3pt accidental double-dagger on B
        rep = verify_lqcd_script(
            main_program=(
                "from opt_einsum import contract\n"
                "from pyquda_utils import core, gamma, source\n"
                "G5 = gamma.gamma(15)\n"
                "B = core.LatticePropagator(None)\n"
                "B.data = contract('AB,wtzyxCBab,CD->wtzyxADba', G5, B.data.conj(), G5)\n"
                "src_seq = source.sequential12(B, 8)\n"
            ),
            task_type="3pt_meson",
        )
        self.assertFalse(rep["ok"])
        self.assertTrue(any("ONE dagger only" in e for e in rep["main_errors"]))

        # 8. covDev outside use() & gatherLattice inside use() & gauge.loop != 4 groups
        rep = verify_lqcd_script(
            main_program=(
                "from pyquda_utils import core\n"
                "def bad(gauge, f):\n"
                "    f2 = gauge.covDev(f, 2)\n"
                "    gauge.loop([[1], [2], [3]], [1.0, 1.0, 1.0])\n"
                "    with gauge.use():\n"
                "        core.gatherLattice([1, 2], [0, -1, -1, -1])\n"
                "    return f2\n"
            )
        )
        self.assertFalse(rep["ok"])
        joined = "\n".join(rep["main_errors"])
        self.assertIn("covDev()", joined)
        self.assertIn("4 path groups", joined)
        self.assertIn("gatherLattice() called inside", joined)

        # 9. Correlator .txt missing Im column & watermark tampering caught by expected_einsum_substrings
        rep = verify_lqcd_script(
            main_program=(
                "import numpy as np\n"
                "from opt_einsum import contract\n"
                "# FROM generate_einsum (baryon_3pt)\n"
                "def run(eps, Cg5, Tmat, p, c3):\n"
                "    x = contract('abc,def,AB,EF,DC,wtzyxHAad,wtzyxGBbe->wtzyxIJcf', eps, eps, Cg5, Cg5, Tmat, p, p)\n"
                "    np.savetxt('out.txt', c3.real)\n"
                "    return x\n"
            ),
            task_type="3pt_baryon",
            expected_einsum_substrings=["AB,abi,GH,fgj,JK,wtzyxHAga,wtzyxGBfb->wtzyxJKij"],
        )
        self.assertFalse(rep["ok"])
        joined = "\n".join(rep["main_errors"])
        self.assertIn("expected einsum subscript", joined)
        self.assertIn(".imag", joined)

        # 10. Slurm MPI mismatch against main.py grid_size
        bad_slurm = (
            "#!/bin/bash\n"
            "#SBATCH --nodes=1\n"
            "#SBATCH --ntasks-per-node=4\n"
            "#SBATCH -n 4\n"
            "mpirun -n 4 python3 main.py ~/.cache 10000\n"
        )
        rep = verify_lqcd_script(
            main_program="grid_size = [1, 1, 2, 4]\n",
            test_submit_script=bad_slurm,
        )
        self.assertFalse(rep["ok"])
        self.assertTrue(any("MPI rank count (4) does not match" in e for e in rep["cross_errors"]))

    def test_catches_3pt_meson_benchmark_mutations(self) -> None:
        base_py = (REPO_ROOT / "benchmark" / "3pt_meson" / "standard" / "benchmark.py").read_text(encoding="utf-8")
        # Baseline passes
        base_rep = verify_lqcd_script(main_program=base_py, task_type="3pt_meson", ensemble_preset="C24P29")
        self.assertTrue(base_rep["ok"], base_rep["errors"])

        # Mutation 1: swap core.init(grid_size, latt_size) -> core.init(latt_size, grid_size)
        m1 = base_py.replace("core.init(grid_size, latt_size", "core.init(latt_size, grid_size")
        self.assertNotEqual(m1, base_py)
        r1 = verify_lqcd_script(main_program=m1, task_type="3pt_meson", ensemble_preset="C24P29")
        self.assertFalse(r1["ok"], "Swapped core.init(latt_size, grid_size) must be caught")

        # Mutation 2: wrong G5 bitmask (5 instead of 15)
        m2 = base_py.replace("gamma.gamma(15)", "gamma.gamma(5)", 1)
        self.assertNotEqual(m2, base_py)
        r2 = verify_lqcd_script(main_program=m2, task_type="3pt_meson", ensemble_preset="C24P29")
        self.assertFalse(r2["ok"], "Wrong G5 bitmask must be caught")

        # Mutation 3: out-of-range gamma.gamma(16)
        m3 = base_py + "\nbad_g = gamma.gamma(16)\n"
        r3 = verify_lqcd_script(main_program=m3, task_type="3pt_meson", ensemble_preset="C24P29")
        self.assertFalse(r3["ok"], "Out-of-range gamma.gamma(16) must be caught")

        # Mutation 4a: targeted dagger removal (replace ONLY `prop_seq_dag.data` in final trace with `prop_seq.data`,
        #              leaving the `prop_seq_dag.data = contract(..., prop_seq.data.conj(), ...)` computation intact!)
        self.assertIn("prop_seq_dag.data,", base_py)
        m4 = base_py.replace("prop_seq_dag.data,", "prop_seq.data,", 1)
        self.assertNotEqual(m4, base_py)
        r4 = verify_lqcd_script(main_program=m4, task_type="3pt_meson", ensemble_preset="C24P29")
        self.assertFalse(r4["ok"], "Passing undaggered prop_seq.data into final trace (with unused prop_seq_dag) must be caught")

        # Mutation 5a: remove core.gatherLattice on multi-rank grid_size=[1,1,1,4]
        m5 = base_py.replace("core.gatherLattice(", "(").replace(", [0, -1, -1, -1])", ")")
        self.assertNotEqual(m5, base_py)
        r5 = verify_lqcd_script(main_program=m5, task_type="3pt_meson", ensemble_preset="C24P29")
        self.assertFalse(r5["ok"], "Missing core.gatherLattice on 4-rank grid must be caught")

        # Mutation 5b: assign core.gatherLattice(...) to `_` and save rank-local `three_pt_local.get()`!
        m5b = base_py.replace(
            "c3_t = core.gatherLattice(three_pt_local.get(), [0, -1, -1, -1])",
            "_ = core.gatherLattice(three_pt_local.get(), [0, -1, -1, -1])\n\t\tc3_t = three_pt_local.get()",
        )
        self.assertNotEqual(m5b, base_py)
        r5b = verify_lqcd_script(main_program=m5b, task_type="3pt_meson", ensemble_preset="C24P29")
        self.assertFalse(r5b["ok"], "Unused gatherLattice with rank-local save must be caught")

        # Mutation 6: wrong valence strange mass (-0.2000 != -0.2356 on C24P29)
        m6 = base_py.replace("-0.2356", "-0.2000")
        self.assertNotEqual(m6, base_py)
        r6 = verify_lqcd_script(main_program=m6, task_type="3pt_meson", ensemble_preset="C24P29")
        self.assertFalse(r6["ok"], "Wrong C24P29 valence mass -0.2000 must be caught")

        # Mutation 7: keyword np.savetxt(fname=out_path, X=c3_t.real, fmt=...) missing index + imag
        m7 = base_py.replace(
            'np.savetxt(out_path, out, fmt=["%d", "%.16e", "%.16e"])',
            'np.savetxt(fname=out_path, X=c3_t.real, fmt=["%d", "%.16e", "%.16e"])',
        )
        self.assertNotEqual(m7, base_py)
        r7 = verify_lqcd_script(main_program=m7, task_type="3pt_meson", ensemble_preset="C24P29")
        self.assertFalse(r7["ok"], "Keyword np.savetxt(fname=..., X=c3_t.real) must be caught")

        # Mutation 5c: per-write & per-column gather provenance — keep original gathered np.savetxt AND add a second
        #              rank-local np.savetxt('local.txt', ...) using three_pt_local.get() with:
        #              (i) np.arange index, (ii) t[:local.size] from c3_t.shape[0], (iii) gathered col 0,
        #              (iv) mixed (gathered Re, local Im), (v) subscript-filled table!
        for label, extra_lines in (
            (
                "arange_idx",
                '\t\t\tlocal_arr = three_pt_local.get()\n'
                '\t\t\tnp.savetxt("local.txt", np.column_stack((np.arange(len(local_arr)), local_arr.real, local_arr.imag)))',
            ),
            (
                "gathered_shape_t_idx",
                '\t\t\tlocal = three_pt_local.get()\n'
                '\t\t\tnp.savetxt("local.txt", np.column_stack((t[:local.size], local.real, local.imag)))',
            ),
            (
                "gathered_col0_local_vals",
                '\t\t\tlocal = three_pt_local.get()\n'
                '\t\t\tnp.savetxt("local.txt", np.column_stack((c3_t[:local.size], local.real, local.imag)))',
            ),
            (
                "mixed_re_gathered_im_local",
                '\t\t\tlocal = three_pt_local.get()\n'
                '\t\t\tnp.savetxt("local.txt", np.column_stack((t[:local.size], c3_t[:local.size].real, local.imag)))',
            ),
            (
                "subscript_filled_local_table",
                '\t\t\tlocal = three_pt_local.get()\n'
                '\t\t\tout_loc = np.zeros((local.size, 3))\n'
                '\t\t\tout_loc[:, 0] = t[:local.size]\n'
                '\t\t\tout_loc[:, 1] = local.real\n'
                '\t\t\tout_loc[:, 2] = local.imag\n'
                '\t\t\tnp.savetxt("local_sub.txt", out_loc)',
            ),
            (
                "single_column_overwrite_on_gathered_table",
                '\t\t\tlocal = three_pt_local.get()\n'
                '\t\t\tout_mut = np.column_stack((t[:local.size], c3_t[:local.size].real, c3_t[:local.size].imag))\n'
                '\t\t\tout_mut[:, 2] = local.imag\n'
                '\t\t\tnp.savetxt("local_mut.txt", out_mut)',
            ),
        ):
            m5c = base_py.replace(
                '\t\t\tnp.savetxt(out_path, out, fmt=["%d", "%.16e", "%.16e"])',
                '\t\t\tnp.savetxt(out_path, out, fmt=["%d", "%.16e", "%.16e"])\n' + extra_lines,
            )
            self.assertNotEqual(m5c, base_py)
            compile(m5c, f"<m5c_{label}>", "exec")
            r5c = verify_lqcd_script(main_program=m5c, task_type="3pt_meson", ensemble_preset="C24P29")
            self.assertFalse(r5c["ok"], f"Rank-local save ({label}) must NOT be masked by gathered index or earlier save")
            self.assertTrue(
                any("gatherLattice" in e for e in r5c["main_errors"]),
                f"Expected gatherLattice error for ({label}), got: {r5c['main_errors']}",
            )

        # Positive diagnostic norm check: scalar AND time-resolved self-norms on prop_seq MUST pass!
        m_diag = base_py.replace(
            "\tprop_seq_dag = core.LatticePropagator(latt_info)",
            "\tnorm_seq = contract('wtzyxABab,wtzyxABab->', prop_seq.data.conj(), prop_seq.data)\n"
            "\tnorm_seq_t = contract('wtzyxABab,wtzyxABab->t', prop_seq.data.conj(), prop_seq.data)\n"
            "\tprop_seq_dag = core.LatticePropagator(latt_info)",
        )
        self.assertNotEqual(m_diag, base_py)
        compile(m_diag, "<m_diag>", "exec")
        r_diag = verify_lqcd_script(main_program=m_diag, task_type="3pt_meson", ensemble_preset="C24P29")
        self.assertTrue(r_diag["ok"], f"Self-norm diagnostics on prop_seq should pass: {r_diag['errors']}")

        # Antiquark-spectator overwrite & valid alias checks
        m_aq_ow = base_py.replace(
            "\tfor current_label, gamma_cur in current_gamma_list:",
            "\tprop_seq_dag.data = prop_seq.data\n\tfor current_label, gamma_cur in current_gamma_list:",
        )
        compile(m_aq_ow, "<m_aq_ow>", "exec")
        r_aq_ow = verify_lqcd_script(main_program=m_aq_ow, task_type="3pt_meson", ensemble_preset="C24P29")
        self.assertFalse(r_aq_ow["ok"], "Overwriting prop_seq_dag.data with prop_seq.data must be caught")

        m_aq_alias = base_py.replace(
            "\tfor current_label, gamma_cur in current_gamma_list:",
            "\tseq_for_trace = prop_seq_dag.data\n\tfor current_label, gamma_cur in current_gamma_list:",
        ).replace("prop_seq_dag.data,", "seq_for_trace,", 1)
        compile(m_aq_alias, "<m_aq_alias>", "exec")
        r_aq_alias = verify_lqcd_script(main_program=m_aq_alias, task_type="3pt_meson", ensemble_preset="C24P29")
        self.assertTrue(r_aq_alias["ok"], f"Valid antiquark-spectator alias failed: {r_aq_alias['errors']}")

        # Quark-spectator meson 3pt flow-sensitive dagger dataflow:
        #   - generated code passes
        #   - replacing prop_fwd_dag.data -> prop_b.data fails
        #   - overwriting prop_fwd_dag.data = prop_b.data (or [:] slice or container alias) before trace fails
        #   - valid alias `fwd_for_trace = prop_fwd_dag.data` passes
        #   - time-resolved conjugate self-norm `contract('wtzyxABab,wtzyxABab->t', prop_seq.data.conj(), prop_seq.data)` passes
        #   - 2-operand cross-contraction `contract('wtzyxABab,wtzyxABab->t', prop_seq.data.conj(), prop_b.data)` fails!
        qspec = generate_meson_3pt("b", "u", "c", "u", "b", "c", gamma_snk="g5", gamma_src="g5", gamma_cur="g1", tseq=8)
        self.assertTrue(qspec["ok"], qspec)
        qspec_script = (
            "import cupy as cp\n"
            "import numpy as np\n"
            "from opt_einsum import contract\n"
            "from pyquda_utils import core, gamma, source\n"
            "def run(latt_info, gauge_stout, prop_l, prop_b, dirac_c):\n"
            + "\n".join("    " + ln for ln in qspec["code"].splitlines())
            + "\n"
            "    return C3_t\n"
        )
        compile(qspec_script, "<qspec_ok>", "exec")
        r_qs_ok = verify_lqcd_script(main_program=qspec_script, task_type="3pt_meson")
        self.assertTrue(r_qs_ok["ok"], f"Valid quark-spectator meson 3pt failed: {r_qs_ok['errors']}")

        self.assertIn("prop_fwd_dag.data,", qspec_script)
        qspec_mut = qspec_script.replace("prop_fwd_dag.data,", "prop_b.data,", 1)
        compile(qspec_mut, "<qspec_bad>", "exec")
        r_qs_bad = verify_lqcd_script(main_program=qspec_mut, task_type="3pt_meson")
        self.assertFalse(r_qs_bad["ok"], "Quark-spectator meson 3pt using undaggered prop_b.data must be caught")
        self.assertTrue(
            any("G5-daggered" in e for e in r_qs_bad["main_errors"]),
            f"Expected G5-daggered error on quark-spectator mutation, got: {r_qs_bad['main_errors']}",
        )

        # Overwrite prop_fwd_dag.data = prop_b.data immediately before trace -> MUST be caught!
        self.assertIn("    three_pt_local = contract(", qspec_script)
        for ow_name, ow_stmt in (
            ("attr_overwrite", "    prop_fwd_dag.data = prop_b.data\n"),
            ("slice_overwrite", "    prop_fwd_dag.data[:] = prop_b.data\n"),
        ):
            qspec_ow = qspec_script.replace(
                "    three_pt_local = contract(",
                ow_stmt + "    three_pt_local = contract(",
                1,
            )
            compile(qspec_ow, f"<qspec_{ow_name}>", "exec")
            r_qs_ow = verify_lqcd_script(main_program=qspec_ow, task_type="3pt_meson")
            self.assertFalse(r_qs_ow["ok"], f"Quark-spectator {ow_name} before trace must be caught")
            self.assertTrue(
                any("G5-daggered" in e for e in r_qs_ow["main_errors"]),
                f"Expected G5-daggered error on {ow_name}, got: {r_qs_ow['main_errors']}",
            )

        # Container alias + overwrite (`fwd_alias = prop_fwd_dag; prop_fwd_dag.data = prop_b.data`) -> MUST be caught!
        qspec_calias_ow = qspec_script.replace(
            "    three_pt_local = contract(",
            "    fwd_alias = prop_fwd_dag\n    prop_fwd_dag.data = prop_b.data\n    three_pt_local = contract(",
            1,
        ).replace("prop_fwd_dag.data,", "fwd_alias.data,", 1)
        compile(qspec_calias_ow, "<qspec_calias_ow>", "exec")
        r_qs_calias_ow = verify_lqcd_script(main_program=qspec_calias_ow, task_type="3pt_meson")
        self.assertFalse(r_qs_calias_ow["ok"], "Container alias after underlying .data overwrite must be caught")

        # Data-view alias + in-place `.data[:] =` overwrite (`fwd_for_trace = prop_fwd_dag.data; prop_fwd_dag.data[:] = prop_b.data`) -> MUST be caught!
        qspec_view_inplace = qspec_script.replace(
            "    three_pt_local = contract(",
            "    fwd_for_trace = prop_fwd_dag.data\n    prop_fwd_dag.data[:] = prop_b.data\n    three_pt_local = contract(",
            1,
        ).replace("prop_fwd_dag.data,", "fwd_for_trace,", 1)
        compile(qspec_view_inplace, "<qspec_view_inplace>", "exec")
        r_qs_view_inplace = verify_lqcd_script(main_program=qspec_view_inplace, task_type="3pt_meson")
        self.assertFalse(r_qs_view_inplace["ok"], "In-place .data[:] overwrite must invalidate .data view aliases")

        # Valid alias `fwd_for_trace = prop_fwd_dag.data` -> MUST pass with 0 errors!
        qspec_alias = qspec_script.replace(
            "    three_pt_local = contract(",
            "    fwd_for_trace = prop_fwd_dag.data\n    three_pt_local = contract(",
            1,
        ).replace("prop_fwd_dag.data,", "fwd_for_trace,", 1)
        compile(qspec_alias, "<qspec_alias>", "exec")
        r_qs_alias = verify_lqcd_script(main_program=qspec_alias, task_type="3pt_meson")
        self.assertTrue(r_qs_alias["ok"], f"Valid quark-spectator alias failed: {r_qs_alias['errors']}")

        # Time-resolved self-norm diagnostic on quark-spectator script -> MUST pass with 0 errors!
        qspec_norm_t = qspec_script.replace(
            "    three_pt_local = contract(",
            "    norm_seq_t = contract('wtzyxABab,wtzyxABab->t', prop_seq.data.conj(), prop_seq.data)\n"
            "    norm_seq_imp = contract('wtzyxABab,wtzyxABab', prop_seq.data.conj(), prop_seq.data)\n"
            "    three_pt_local = contract(",
            1,
        )
        compile(qspec_norm_t, "<qspec_norm_t>", "exec")
        r_qs_norm_t = verify_lqcd_script(main_program=qspec_norm_t, task_type="3pt_meson")
        self.assertTrue(r_qs_norm_t["ok"], f"Time-resolved/implicit scalar self-norm diagnostic should pass: {r_qs_norm_t['errors']}")

        # Negative controls: 2-operand cross-contractions (explicit `->t` AND implicit output without `->`) -> MUST fail!
        for bad_label, bad_stmt in (
            ("explicit_t", "    bad_2op = contract('wtzyxABab,wtzyxABab->t', prop_seq.data.conj(), prop_b.data)\n"),
            ("implicit_t", "    bad_2op = contract('wtzyxABab,wzyxABab', prop_seq.data.conj(), prop_b.data[:, 0])\n"),
        ):
            qspec_bad_2op = qspec_script.replace(
                "    three_pt_local = contract(",
                bad_stmt + "    three_pt_local = contract(",
                1,
            )
            compile(qspec_bad_2op, f"<qspec_bad_2op_{bad_label}>", "exec")
            r_qs_bad_2op = verify_lqcd_script(main_program=qspec_bad_2op, task_type="3pt_meson")
            self.assertFalse(r_qs_bad_2op["ok"], f"2-operand cross-contraction ({bad_label}) must NOT be skipped")

    def test_static_check_p1_and_p2_precision_fixes(self) -> None:
        # 1) Empty verify call and unknown explicit preset rejected
        self.assertFalse(verify_lqcd_script()["ok"])
        r_unk_pre = verify_lqcd_script(main_program="x = 1\n", ensemble_preset="NO_SUCH_PRESET")
        self.assertFalse(r_unk_pre["ok"])

        # 2) Host contraction NOT misclassified as CuPy GPU array
        r_host = verify_lqcd_script(
            main_program=(
                "import numpy as np\n"
                "from opt_einsum import contract\n"
                "x = contract('i->i', np.ones(3))\n"
                "y = np.asarray(x)\n"
            )
        )
        self.assertTrue(r_host["ok"], f"Host contraction false positive: {r_host['errors']}")

        # 3) Scalar-reduced true_res (including arithmetic, scalar call index, and `.all()` on comparisons) passes;
        #    bare array, slice, fancy indexing, empty-tuple `[()]`, and non-reducing `.astype(float)` caught!
        r_tr_ok = verify_lqcd_script(
            main_program=(
                "import numpy as np\n"
                "def chk(p, i):\n"
                "    r = max(p.true_res)\n"
                "    if r > 1e-8:\n"
                "        raise RuntimeError('bad')\n"
                "    if 2 * max(p.true_res) > 1e-8:\n"
                "        raise RuntimeError('bad2')\n"
                "    if p.true_res[0] > 1e-8:\n"
                "        raise RuntimeError('bad0')\n"
                "    if p.true_res[int(i)] > 1e-8:\n"
                "        raise RuntimeError('bad_int')\n"
                "    if (p.true_res > 0).all():\n"
                "        pass\n"
                "    assert (p.true_res >= 0).all()\n"
            )
        )
        self.assertTrue(r_tr_ok["ok"], f"Reduced true_res false positive: {r_tr_ok['errors']}")

        for bad_tr in (
            "def chk(p):\n    if p.true_res:\n        pass\n",
            "def chk(p):\n    if p.true_res[:] > 0:\n        pass\n",
            "def chk(p):\n    if p.true_res[[0, 1]]:\n        pass\n",
            "def chk(p):\n    if p.true_res[[0, 1]] > 0:\n        pass\n",
            "def chk(p):\n    if p.true_res[()]:\n        pass\n",
            "def chk(p):\n    if p.true_res[()] > 0:\n        pass\n",
            "def chk(p):\n    if p.true_res.astype(float):\n        pass\n",
            "def chk(p):\n    if p.true_res.astype(float) > 0:\n        pass\n",
            "def chk(p):\n    assert p.true_res > 0\n",
            "def chk(p):\n    return 1 if p.true_res > 0 else 0\n",
            "def chk(p):\n    if not p.true_res:\n        pass\n",
        ):
            r_tr_bad = verify_lqcd_script(main_program=bad_tr)
            self.assertFalse(r_tr_bad["ok"], f"Should catch unreduced true_res: {bad_tr}")

        # 4) covDev BEFORE loadGauge AND after CONDITIONAL `if flag: loadGauge` MUST both be caught,
        #    while a terminated else-branch (`if flag: loadGauge else: return`) MUST pass!
        for bad_cov in (
            "def run(gauge, f):\n    out = gauge.pure_gauge.covDev(f, 2)\n    gauge.pure_gauge.loadGauge(gauge)\n    return out\n",
            "def run(gauge, f, flag):\n    if flag:\n        gauge.pure_gauge.loadGauge(gauge)\n    return gauge.pure_gauge.covDev(f, 2)\n",
        ):
            r_cov = verify_lqcd_script(main_program=bad_cov)
            self.assertFalse(r_cov["ok"], f"Should catch invalid covDev in:\n{bad_cov}")
            self.assertTrue(any("covDev" in e for e in r_cov["main_errors"]))

        for ok_cov in (
            "def run(gauge, f, flag):\n    if flag:\n        gauge.pure_gauge.loadGauge(gauge)\n    else:\n        return None\n    return gauge.pure_gauge.covDev(f, 2)\n",
            "def run(gauge, f, flag):\n    if not flag:\n        raise RuntimeError('skip')\n    else:\n        gauge.pure_gauge.loadGauge(gauge)\n    return gauge.pure_gauge.covDev(f, 2)\n",
        ):
            r_cov_ok = verify_lqcd_script(main_program=ok_cov)
            self.assertTrue(r_cov_ok["ok"], f"Terminated branch before covDev should pass: {r_cov_ok['errors']}")

        # 4b) Direct `from pyquda_utils.gamma import gamma` MUST NOT bypass mask/range validation!
        r_dgam = verify_lqcd_script(
            main_program=(
                "from pyquda_utils.gamma import gamma\n"
                "G5 = gamma(5)\n"
                "g_bad = gamma(16)\n"
            )
        )
        self.assertFalse(r_dgam["ok"])
        self.assertTrue(any("expected bitmask 15" in e for e in r_dgam["main_errors"]))
        self.assertTrue(any("range 0..15" in e for e in r_dgam["main_errors"]))

        # 4c) Odd local Lx grid_size=[8, 1, 1, 1] on C24P29 caught; valid override [1, 1, 1, 2] allowed
        r_odd_g = verify_lqcd_script(
            main_program="latt_size = [24, 24, 24, 72]\ngrid_size = [8, 1, 1, 1]\n",
            ensemble_preset="C24P29",
        )
        self.assertFalse(r_odd_g["ok"])
        self.assertTrue(any("odd local Lx" in e for e in r_odd_g["main_errors"]))

        # 5) Invalid einsum output labels & repeated ellipses caught; valid ellipsis & scalar pass
        for bad_ein in (
            "from opt_einsum import contract\ndef f(a): return contract('ab->c', a)\n",
            "from opt_einsum import contract\ndef f(a): return contract('ab->aa', a)\n",
            "from opt_einsum import contract\ndef f(a): return contract('...i...->i', a)\n",
            "from opt_einsum import contract\ndef f(a): return contract('...i->...i...', a)\n",
        ):
            r_eb = verify_lqcd_script(main_program=bad_ein)
            self.assertFalse(r_eb["ok"], f"Should catch invalid einsum: {bad_ein}")
        r_ein_ok = verify_lqcd_script(
            main_program=(
                "from opt_einsum import contract\n"
                "def f(a, b):\n"
                "    x = contract('...ab,...bc->...ac', a, b)\n"
                "    y = contract('ab,ab->', a, b)\n"
                "    return x, y\n"
            )
        )
        self.assertTrue(r_ein_ok["ok"], f"Valid ellipsis/scalar einsum false positive: {r_ein_ok['errors']}")

        # 6) Slurm long option with space (--ntasks 4) vs srun -n 8 caught, and comment-only .py caught
        r_sl_bad = verify_lqcd_script(
            test_submit_script=(
                "#!/bin/bash\n"
                "#SBATCH --ntasks 4\n"
                "srun -n 8 python3 main.py\n"
            )
        )
        self.assertFalse(r_sl_bad["ok"])
        r_sl_cmt = verify_lqcd_script(
            test_submit_script="#!/bin/bash\n#SBATCH -n 4\n# python3 main.py\necho hi\n"
        )
        self.assertFalse(r_sl_cmt["ok"])

        # 7) open(file=..., mode=...) keyword call passes; AST savetxt tracking catches real-only even with '# .imag' comment
        r_open = verify_lqcd_script(main_program="f = open(file='out.txt', mode='w')\nf.close()\n")
        self.assertTrue(r_open["ok"], f"Keyword open() false positive: {r_open['errors']}")

        r_save = verify_lqcd_script(
            main_program=(
                "import numpy as np\n"
                "def save(t, c):\n"
                "    # note: .imag intentionally omitted in this buggy snippet\n"
                "    out = np.column_stack((t, c.real))\n"
                "    np.savetxt('pion.txt', out)\n"
            ),
            task_type="2pt_local",
        )
        self.assertFalse(r_save["ok"])
        self.assertTrue(any("real" in e.lower() or "imag" in e.lower() for e in r_save["main_errors"]))

        # 8) Hallucinated LatticeInfo grid attributes (.gx/.gy/.gz/.gt/.Gx/.Gy/.Gz/.Gt) caught;
        #    valid grid_coord[3]/grid_size[3]/Lt/GLt and unrelated object attrs pass!
        for bad_li in (
            "def f(latt_info):\n    return 8 - latt_info.gt * latt_info.Lt\n",
            "def f(latt_info):\n    return latt_info.gx + latt_info.Gt\n",
            "from pyquda_utils import core\ninfo = core.LatticeInfo([24, 24, 24, 72], -1, 1.0)\nx = info.gt\n",
            "def f(gauge):\n    return gauge.latt_info.gt\n",
        ):
            r_li_bad = verify_lqcd_script(main_program=bad_li)
            self.assertFalse(r_li_bad["ok"], f"Should catch hallucinated LatticeInfo attr in: {bad_li}")
            self.assertTrue(
                any("grid_coord" in e and "grid_size" in e for e in r_li_bad["main_errors"]),
                f"Expected grid_coord/grid_size guidance, got: {r_li_bad['main_errors']}",
            )
        r_li_ok = verify_lqcd_script(
            main_program=(
                "from pyquda_utils import core\n"
                "def f(latt_info, gammas):\n"
                "    return latt_info.grid_coord[3] * latt_info.Lt + latt_info.grid_size[3] + gammas.Gt\n"
            )
        )
        self.assertTrue(r_li_ok["ok"], f"Valid LatticeInfo / unrelated attr false positive: {r_li_ok['errors']}")

        # 9) verify_lqcd_script path inputs: test_submit_script_path & full_submit_script_path (valid, mismatch, conflict, missing)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            py_p = tdir / "main.py"
            sh_ok = tdir / "submit_test.sh"
            sh_full = tdir / "submit_full.sh"
            sh_bad = tdir / "submit_bad.sh"
            py_p.write_text("latt_size = [24, 24, 24, 72]\ngrid_size = [1, 1, 1, 4]\n", encoding="utf-8")
            sh_ok.write_text(
                "#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=4\n#SBATCH -n 4\n"
                "mpirun -n 4 python3 main.py ~/.cache 10000\n",
                encoding="utf-8",
            )
            sh_full.write_text(
                "#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=4\n#SBATCH -n 4\n"
                "#SBATCH --array=10000-10100:50\n"
                "mpirun -n 4 python3 main.py ~/.cache ${SLURM_ARRAY_TASK_ID}\n",
                encoding="utf-8",
            )
            sh_bad.write_text(
                "#!/bin/bash\n#SBATCH --nodes=2\n#SBATCH --ntasks-per-node=4\n#SBATCH -n 8\n"
                "mpirun -n 8 python3 main.py ~/.cache 10000\n",
                encoding="utf-8",
            )

            r_paths_ok = verify_lqcd_script(
                main_program_path="main.py",
                test_submit_script_path="submit_test.sh",
                full_submit_script_path="submit_full.sh",
                ensemble_preset="C24P29",
                workspace_root=str(tdir),
            )
            self.assertTrue(r_paths_ok["ok"], f"Valid *_path verify failed: {r_paths_ok['errors']}")
            self.assertEqual(r_paths_ok["metadata"]["submit_test"]["path"], str(sh_ok.resolve()))
            self.assertEqual(r_paths_ok["metadata"]["submit_full"]["path"], str(sh_full.resolve()))

            # Cross-file MPI mismatch via test_submit_script_path caught!
            r_paths_mis = verify_lqcd_script(
                main_program_path=str(py_p),
                test_submit_script_path=str(sh_bad),
                ensemble_preset="C24P29",
            )
            self.assertFalse(r_paths_mis["ok"])
            self.assertTrue(any("MPI rank count (8)" in e for e in r_paths_mis["cross_errors"]))

            # Conflicting inline + path rejected cleanly
            r_conflict = verify_lqcd_script(
                test_submit_script=sh_ok.read_text(encoding="utf-8"),
                test_submit_script_path=str(sh_ok),
            )
            self.assertFalse(r_conflict["ok"])
            self.assertTrue(any("not both" in e for e in r_conflict["test_sh_errors"]))

            # Missing full_submit_script_path rejected cleanly
            r_missing_sh = verify_lqcd_script(full_submit_script_path=str(tdir / "nope.sh"))
            self.assertFalse(r_missing_sh["ok"])
            self.assertTrue(any("not found" in e for e in r_missing_sh["full_sh_errors"]))


# ===========================================================================
# 6. Stdio MCP Server JSON-RPC 2.0 & CLI End-to-End Tests
# ===========================================================================


class TestMCPServerAndCLI(unittest.TestCase):
    EXPECTED_TOOLS = {
        "generate_meson_2pt",
        "generate_baryon_2pt",
        "generate_meson_3pt",
        "generate_baryon_3pt",
        "generate_multi_hadron_2pt",
        "get_ensemble_preset",
        "render_slurm_script",
        "verify_lqcd_script",
        "probe_gauge_header",
    }

    def _run_mcp_session(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        stdin_payload = "".join(json.dumps(req) + "\n" for req in requests)
        proc = subprocess.run(
            [sys.executable, str(MCP_SERVER_PATH)],
            input=stdin_payload,
            text=True,
            capture_output=True,
            cwd=tempfile.gettempdir(),  # Verify Path(__file__).resolve() works from ANY cwd!
            timeout=20,
            check=True,
        )
        self.assertEqual(proc.stderr.strip(), "", f"Unexpected stderr from MCP server: {proc.stderr}")
        responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        return responses

    def test_mcp_initialize_tools_list_and_all_9_tool_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Synthesize a tiny LIME file for probe_gauge_header call
            lime_path = Path(tmp) / "sample.lime"
            xml = b"<scidacFile><dims>24 24 24 72</dims></scidacFile>"
            hdr = struct.pack(">IHHQ128s", 0x456789AB, 1, 0, len(xml), b"scidac-private-file-xml".ljust(128, b"\x00"))
            lime_path.write_bytes(hdr + xml + b"\x00" * ((-len(xml)) % 8))

            requests = [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "lqcd-test", "version": "1.0.0"},
                    },
                },
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "ping"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "generate_meson_2pt", "arguments": {"antiquark": "u", "quark": "d", "gamma_snk": "vector", "gamma_src": "vector", "nonlocal": True}}},
                {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "generate_baryon_2pt", "arguments": {"quark_a": "u", "quark_b": "d", "quark_c": "u", "projector": "P_minus"}}},
                {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "generate_baryon_2pt", "arguments": {"quark_a": "d", "quark_b": "d", "quark_c": "s", "diquark_gamma": "Cg5"}}},
                {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "generate_meson_3pt", "arguments": {"src_antiquark": "u", "src_quark": "b", "sink_antiquark": "u", "snk_quark": "c", "current_antiquark": "c", "current_quark": "b", "gamma_cur": "gamma_x@gamma_5"}}},
                {"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "generate_baryon_3pt", "arguments": {"src_a": "u", "src_b": "d", "src_c": "b", "snk_a": "u", "snk_b": "d", "snk_c": "c", "current_antiquark": "c", "current_quark": "b", "current_gamma": "gamma_x@gamma_5"}}},
                {"jsonrpc": "2.0", "id": 15, "method": "tools/call", "params": {"name": "generate_multi_hadron_2pt", "arguments": {"specs": [{"type": "meson", "flavors": ["u", "d"], "gamma": "g5"}], "out_name": "pi"}}},
                {"jsonrpc": "2.0", "id": 16, "method": "tools/call", "params": {"name": "get_ensemble_preset", "arguments": {"preset": "C24P29"}}},
                {"jsonrpc": "2.0", "id": 17, "method": "tools/call", "params": {"name": "render_slurm_script", "arguments": {"preset": "F32P30", "mode": "test", "job_name": "f32_test"}}},
                {"jsonrpc": "2.0", "id": 18, "method": "tools/call", "params": {"name": "verify_lqcd_script", "arguments": {"main_program": "x = 1\n"}}},
                {"jsonrpc": "2.0", "id": 19, "method": "tools/call", "params": {"name": "probe_gauge_header", "arguments": {"path": str(lime_path)}}},
            ]

            resps = {r["id"]: r for r in self._run_mcp_session(requests)}

            # Initialize
            self.assertEqual(resps[1]["result"]["serverInfo"]["name"], "lqcd_tools")
            self.assertEqual(resps[2]["result"], {})

            # tools/list: exact 9 tools + Codex 0.174.0 readOnlyHint annotations on EVERY tool
            tools = resps[3]["result"]["tools"]
            self.assertEqual(len(tools), 9)
            self.assertEqual({t["name"] for t in tools}, self.EXPECTED_TOOLS)
            for tool in tools:
                self.assertEqual(
                    tool.get("annotations"),
                    {
                        "readOnlyHint": True,
                        "destructiveHint": False,
                        "idempotentHint": True,
                        "openWorldHint": False,
                    },
                    f"Missing/wrong readOnlyHint annotations on tool {tool['name']}",
                )
                # Ensure every schema property has explicit 'type' or 'anyOf' (OpenAI strict JSON Schema)
                props = tool.get("inputSchema", {}).get("properties", {})
                for pname, pschema in props.items():
                    self.assertTrue(
                        "type" in pschema or "anyOf" in pschema,
                        f"Tool {tool['name']} param {pname} missing type/anyOf in inputSchema",
                    )
                if tool["name"] == "generate_meson_2pt":
                    self.assertIn(">= 0", tool["description"])
                    self.assertNotIn("> 0", tool["description"])

            # Check each tools/call response payload
            def _payload(rid: int) -> tuple[dict[str, Any], bool]:
                r = resps[rid]["result"]
                return json.loads(r["content"][0]["text"]), bool(r["isError"])

            p10, err10 = _payload(10)
            self.assertFalse(err10)
            self.assertTrue(p10["nonlocal"])
            self.assertIn("gamma.gamma(4)", p10["code"])

            p11, err11 = _payload(11)
            self.assertFalse(err11)
            self.assertIn("0.5 * (I4 - Gt)", p11["code"])

            p12, err12 = _payload(12)
            self.assertTrue(err12)
            self.assertEqual(p12["error_code"], "vanishing_identical_flavor_diquark")

            p13, err13 = _payload(13)
            self.assertFalse(err13)
            self.assertIn("gamma.gamma(14)", p13["code"])

            p14, err14 = _payload(14)
            self.assertFalse(err14)
            self.assertIn("gamma.gamma(14)", p14["code"])

            p15, err15 = _payload(15)
            self.assertFalse(err15)
            self.assertEqual(p15["n_topologies"], 1)

            p16, err16 = _payload(16)
            self.assertFalse(err16)
            self.assertAlmostEqual(p16["quark_mass"]["strange"], -0.2356)

            p17, err17 = _payload(17)
            self.assertFalse(err17)
            self.assertEqual((p17["nodes"], p17["ntasks_per_node"], p17["mpi_num"]), (2, 4, 8))

            p18, err18 = _payload(18)
            self.assertFalse(err18)
            self.assertTrue(p18["ok"])

            p19, err19 = _payload(19)
            self.assertFalse(err19)
            self.assertEqual(p19["geometry"], [24, 24, 24, 72])

    def test_cli_verify_module_invocation(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PLUGIN_ROOT)
        bench_py = REPO_ROOT / "benchmark" / "2pt_local" / "standard" / "benchmark.py"
        bench_sh = REPO_ROOT / "benchmark" / "2pt_local" / "standard" / "submit.sh"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "lqcd_tools",
                "verify",
                str(bench_py),
                "--test-sh",
                str(bench_sh),
                "--task-type",
                "2pt_local",
                "--preset",
                "C24P29",
            ],
            env=env,
            text=True,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"CLI verify failed: {proc.stdout}\n{proc.stderr}")
        out = json.loads(proc.stdout)
        self.assertTrue(out["ok"])

    def test_mcp_manifest_launch_negative_ndjson_schema_and_stream_survival(self) -> None:
        # 1) Launch via plugins/lqcd-master/.mcp.json manifest directly!
        mcp_manifest = json.loads((PLUGIN_ROOT / ".mcp.json").read_text(encoding="utf-8"))
        srv_cfg = mcp_manifest["mcpServers"]["lqcd_tools"]
        cmd = [sys.executable if srv_cfg["command"] == "python3" else srv_cfg["command"]] + list(srv_cfg["args"])
        launch_cwd = (PLUGIN_ROOT / srv_cfg.get("cwd", ".")).resolve()

        with tempfile.TemporaryDirectory() as tmp:
            ws_dir = Path(tmp)
            sample_py = ws_dir / "main.py"
            sample_py.write_text("latt_size = [24, 24, 24, 72]\ngrid_size = [1, 1, 1, 4]\n", encoding="utf-8")
            sample_sh = ws_dir / "submit.sh"
            sample_sh.write_text(
                "#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=4\n#SBATCH -n 4\n"
                "mpirun -n 4 python3 main.py ~/.cache 10000\n",
                encoding="utf-8",
            )
            bad_preset_yaml = ws_dir / "bad_preset.yaml"
            bad_preset_yaml.write_text(
                "DATE_MASS:\n"
                "  dimensions: [16, 16, 16, 32]\n"
                "  process_grid: [1, 1, 1, 4]\n"
                "  quark_mass:\n"
                "    light: 2026-01-01\n",
                encoding="utf-8",
            )

            raw_lines = [
                # Valid initialize with unknown protocolVersion -> negotiates back DEFAULT_PROTOCOL_VERSION, NOT "unknown"!
                json.dumps({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "unknown",
                        "capabilities": {},
                        "clientInfo": {"name": "test-client", "version": "0.1"},
                    },
                }),
                # Invalid initialize ({} and bad field types) -> MUST return -32602!
                json.dumps({"jsonrpc": "2.0", "id": 88, "method": "initialize", "params": {}}),
                json.dumps({
                    "jsonrpc": "2.0",
                    "id": 89,
                    "method": "initialize",
                    "params": {"protocolVersion": None, "capabilities": 3, "clientInfo": False},
                }),
                # Bare JSON null -> MUST return -32600 and NOT terminate stream!
                "null",
                # MCP forbids id: null on requests -> ping with id: null MUST return -32600!
                json.dumps({"jsonrpc": "2.0", "id": None, "method": "ping"}),
                # Wrong jsonrpc version -> -32600
                json.dumps({"jsonrpc": "1.0", "id": 90, "method": "ping"}),
                # Missing method -> -32600
                json.dumps({"jsonrpc": "2.0", "id": 91}),
                # Notification (no id) for tools/list -> MUST emit ZERO response!
                json.dumps({"jsonrpc": "2.0", "method": "tools/list"}),
                # Malformed JSON -> -32700 parse error
                "{bad json",
                # Explicit arguments: null -> MUST return -32602 (NOT coerce to {})!
                json.dumps({"jsonrpc": "2.0", "id": 100, "method": "tools/call", "params": {"name": "get_ensemble_preset", "arguments": None}}),
                # String "false" for boolean nonlocal -> MUST fail strict schema validation (NOT bool("false")==True!)
                json.dumps({"jsonrpc": "2.0", "id": 92, "method": "tools/call", "params": {"name": "generate_meson_2pt", "arguments": {"antiquark": "u", "quark": "d", "nonlocal": "false"}}}),
                # Unknown property -> MUST fail additionalProperties=False
                json.dumps({"jsonrpc": "2.0", "id": 93, "method": "tools/call", "params": {"name": "generate_meson_2pt", "arguments": {"antiquark": "u", "quark": "d", "bogus_extra": 1}}}),
                # Unknown key inside multi_hadron spec item (`projetor` typo) -> MUST fail strict items schema!
                json.dumps({"jsonrpc": "2.0", "id": 101, "method": "tools/call", "params": {"name": "generate_multi_hadron_2pt", "arguments": {"specs": [{"type": "baryon", "flavors": ["u", "d", "s"], "projetor": "P_minus"}]}}}),
                # Relative workspace_root="." -> MUST be rejected unconditionally at dispatch!
                json.dumps({"jsonrpc": "2.0", "id": 102, "method": "tools/call", "params": {"name": "get_ensemble_preset", "arguments": {"workspace_root": "."}}}),
                # Missing both snk_antiquark and sink_antiquark -> MUST fail anyOf schema
                json.dumps({"jsonrpc": "2.0", "id": 94, "method": "tools/call", "params": {"name": "generate_meson_3pt", "arguments": {"src_antiquark": "u", "src_quark": "c", "snk_quark": "s", "current_antiquark": "s", "current_quark": "c"}}}),
                # Empty verify_lqcd_script -> MUST fail anyOf schema
                json.dumps({"jsonrpc": "2.0", "id": 95, "method": "tools/call", "params": {"name": "verify_lqcd_script", "arguments": {}}}),
                # Relative main_program_path without workspace_root -> MUST be rejected (no silent plugin_root read!)
                json.dumps({"jsonrpc": "2.0", "id": 96, "method": "tools/call", "params": {"name": "verify_lqcd_script", "arguments": {"main_program_path": "main.py"}}}),
                # Same relative path WITH explicit workspace_root + test_submit_script_path -> MUST succeed!
                json.dumps({"jsonrpc": "2.0", "id": 97, "method": "tools/call", "params": {"name": "verify_lqcd_script", "arguments": {"main_program_path": "main.py", "test_submit_script_path": "submit.sh", "workspace_root": str(ws_dir)}}}),
                # Relative test_submit_script_path without workspace_root -> MUST be rejected!
                json.dumps({"jsonrpc": "2.0", "id": 103, "method": "tools/call", "params": {"name": "verify_lqcd_script", "arguments": {"test_submit_script_path": "submit.sh"}}}),
                # Absolute test_submit_script_path alone (satisfies anyOf!) -> MUST succeed!
                json.dumps({"jsonrpc": "2.0", "id": 104, "method": "tools/call", "params": {"name": "verify_lqcd_script", "arguments": {"test_submit_script_path": str(sample_sh)}}}),
                # Malformed YAML date mass -> MUST return structured isError without crashing server
                json.dumps({"jsonrpc": "2.0", "id": 98, "method": "tools/call", "params": {"name": "get_ensemble_preset", "arguments": {"preset": "DATE_MASS", "presets_path": str(bad_preset_yaml)}}}),
                # Final ping -> proves server survived EVERY negative frame above!
                json.dumps({"jsonrpc": "2.0", "id": 999, "method": "ping"}),
            ]

            proc = subprocess.run(
                cmd,
                input="\n".join(raw_lines) + "\n",
                text=True,
                capture_output=True,
                cwd=str(launch_cwd),
                timeout=20,
                check=True,
            )
            self.assertEqual(proc.stderr.strip(), "", f"Unexpected stderr: {proc.stderr}")
            out_msgs = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]

            # Expect 21 responses (22 inputs minus 1 silent notification)
            self.assertEqual(len(out_msgs), 21, f"Got {len(out_msgs)} responses: {out_msgs}")

            by_id = {m.get("id"): m for m in out_msgs if m.get("id") is not None}
            null_id_msgs = [m for m in out_msgs if m.get("id") is None]
            # null + id:null ping + {bad json -> three error messages with id: None
            self.assertEqual(sorted(m["error"]["code"] for m in null_id_msgs), [-32700, -32600, -32600])

            # Protocol negotiation & invalid initialize rejection
            self.assertEqual(by_id[1]["result"]["protocolVersion"], "2024-11-05")
            self.assertNotEqual(by_id[1]["result"]["protocolVersion"], "unknown")
            self.assertEqual(by_id[88]["error"]["code"], -32602)
            self.assertEqual(by_id[89]["error"]["code"], -32602)

            # Envelope & explicit arguments: null errors
            self.assertEqual(by_id[90]["error"]["code"], -32600)
            self.assertEqual(by_id[91]["error"]["code"], -32600)
            self.assertEqual(by_id[100]["error"]["code"], -32602)

            # Schema & path & serialization boundary errors
            for rid in (92, 93, 94, 95, 96, 98, 101, 102, 103):
                self.assertTrue(by_id[rid]["result"]["isError"], f"Request id={rid} should return isError=True: {by_id[rid]}")
            for rid in (97, 104):
                self.assertFalse(by_id[rid]["result"]["isError"], f"Request id={rid} should pass: {by_id[rid]}")

            # Stream survival
            self.assertEqual(by_id[999]["result"], {})

    def test_mcp_content_length_zero_and_malformed_framing_preserves_stream(self) -> None:
        ping_body = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
        stream_bytes = (
            b"Content-Length: 0\r\n\r\n"
            b"Content-Length: 1\r\n\r\n{"
            + f"Content-Length: {len(ping_body)}\r\n\r\n".encode("ascii")
            + ping_body
        )
        proc = subprocess.run(
            [sys.executable, str(MCP_SERVER_PATH)],
            input=stream_bytes,
            capture_output=True,
            cwd=tempfile.gettempdir(),
            timeout=15,
            check=True,
        )
        self.assertEqual(proc.stderr, b"", f"Unexpected stderr: {proc.stderr!r}")
        raw = proc.stdout
        # Parse all Content-Length frames from stdout (every reply MUST stay Content-Length framed!)
        frames: list[dict[str, Any]] = []
        pos = 0
        while pos < len(raw):
            hdr_end = raw.index(b"\r\n\r\n", pos)
            hdr_text = raw[pos:hdr_end].decode("ascii")
            self.assertTrue(hdr_text.lower().startswith("content-length:"), f"Non-CL reply: {hdr_text!r}")
            clen = int(hdr_text.split(":", 1)[1].strip())
            body_start = hdr_end + 4
            body_end = body_start + clen
            frames.append(json.loads(raw[body_start:body_end].decode("utf-8")))
            pos = body_end
        self.assertEqual(len(frames), 3, f"Expected 3 Content-Length frames, got {frames}")
        self.assertEqual(frames[0]["error"]["code"], -32700)
        self.assertEqual(frames[1]["error"]["code"], -32700)
        self.assertEqual(frames[2]["id"], 7)
        self.assertEqual(frames[2]["result"], {})

        # Truncated Content-Length header followed by immediate EOF (0 body bytes for length=1) MUST emit -32700!
        proc_eof = subprocess.run(
            [sys.executable, str(MCP_SERVER_PATH)],
            input=b"Content-Length: 1\r\n\r\n",
            capture_output=True,
            cwd=tempfile.gettempdir(),
            timeout=15,
            check=True,
        )
        self.assertEqual(proc_eof.stderr, b"")
        raw_eof = proc_eof.stdout
        self.assertTrue(raw_eof.lower().startswith(b"content-length:"), f"Expected CL-framed -32700, got {raw_eof!r}")
        hdr_end = raw_eof.index(b"\r\n\r\n")
        clen = int(raw_eof[:hdr_end].decode("ascii").split(":", 1)[1].strip())
        eof_msg = json.loads(raw_eof[hdr_end + 4 : hdr_end + 4 + clen].decode("utf-8"))
        self.assertEqual(eof_msg["error"]["code"], -32700)

    def test_post_edit_verify_hook_fixtures(self) -> None:
        hook_py = PLUGIN_ROOT / "hooks" / "post_edit_verify.py"
        self.assertTrue(hook_py.is_file())

        def _run_hook(event: dict[str, Any]) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, str(hook_py)],
                input=json.dumps(event),
                text=True,
                capture_output=True,
                timeout=15,
                check=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            buggy_py = "from pyquda_utils import gamma\nvec = [gamma.gamma(1), gamma.gamma(2), gamma.gamma(3)]\n"

            # 1) Quoted paths with spaces: cp 'my dir/main.py' 'out dir/main.py' -> inspects ONLY destination
            (root / "my dir").mkdir()
            (root / "out dir").mkdir()
            (root / "my dir" / "main.py").write_text("x = 1\n", encoding="utf-8")
            (root / "out dir" / "main.py").write_text(buggy_py, encoding="utf-8")
            p1 = _run_hook({
                "cwd": str(root),
                "tool_name": "Bash",
                "tool_input": {"command": "cp 'my dir/main.py' 'out dir/main.py'"},
            })
            self.assertEqual(p1.returncode, 0)
            self.assertIn("gamma.gamma(3)", p1.stdout)

            # 2) Redirection: python main.py > log.txt -> MUST NOT report main.py (only log.txt was written)
            (root / "main.py").write_text(buggy_py, encoding="utf-8")
            p2 = _run_hook({
                "cwd": str(root),
                "tool_name": "Bash",
                "tool_input": {"command": "python3 main.py > log.txt"},
            })
            self.assertEqual(p2.returncode, 0)
            self.assertEqual(p2.stdout.strip(), "", f"Redirection should not flag main.py: {p2.stdout}")

            # 3) tool_input.workdir + cd sub && tee main.py
            sub = root / "wd" / "sub"
            sub.mkdir(parents=True)
            (sub / "main.py").write_text(buggy_py, encoding="utf-8")
            p3 = _run_hook({
                "cwd": str(root),
                "tool_name": "Bash",
                "tool_input": {"workdir": str(root / "wd"), "command": "cd sub && tee main.py"},
            })
            self.assertEqual(p3.returncode, 0)
            self.assertIn("gamma.gamma(3)", p3.stdout)

            # 4) apply_patch move/update -> inspects destination path
            moved = root / "renamed_main.py"
            moved.write_text(buggy_py, encoding="utf-8")
            p4 = _run_hook({
                "cwd": str(root),
                "tool_name": "apply_patch",
                "tool_input": {"command": "*** Begin Patch\n*** Update File: old_main.py\n*** Move to: renamed_main.py\n*** End Patch\n"},
            })
            self.assertEqual(p4.returncode, 0)
            self.assertIn("gamma.gamma(3)", p4.stdout)

            # 5) Deleted file -> silent exit 0
            p5 = _run_hook({
                "cwd": str(root),
                "tool_name": "apply_patch",
                "tool_input": {"command": "*** Begin Patch\n*** Delete File: nonexistent_deleted.py\n*** End Patch\n"},
            })
            self.assertEqual(p5.returncode, 0)
            self.assertEqual(p5.stdout.strip(), "")

            # 6) Semicolon + newline (`echo ok;\ncp a.py b.py`) -> detects b.py
            (root / "a.py").write_text("x = 1\n", encoding="utf-8")
            (root / "b.py").write_text(buggy_py, encoding="utf-8")
            p6 = _run_hook({
                "cwd": str(root),
                "tool_name": "Bash",
                "tool_input": {"command": "echo ok;\ncp a.py b.py"},
            })
            self.assertEqual(p6.returncode, 0)
            self.assertIn("gamma.gamma(3)", p6.stdout)

            # 7) Quoted heredoc string (`echo '<<EOF'\ntee main.py`) -> MUST NOT swallow tee main.py
            p7 = _run_hook({
                "cwd": str(root),
                "tool_name": "Bash",
                "tool_input": {"command": "echo '<<EOF'\ntee main.py"},
            })
            self.assertEqual(p7.returncode, 0)
            self.assertIn("gamma.gamma(3)", p7.stdout)

            # 8) Quoted redirection operator (`echo '>' main.py`) -> MUST NOT falsely flag main.py
            p8 = _run_hook({
                "cwd": str(root),
                "tool_name": "Bash",
                "tool_input": {"command": "echo '>' main.py"},
            })
            self.assertEqual(p8.returncode, 0)
            self.assertEqual(p8.stdout.strip(), "", f"Quoted '>' must not flag main.py: {p8.stdout}")

            # 9) Trailing `# comment` between two copies -> MUST NOT drop first destination b.py
            (root / "c.py").write_text("x = 1\n", encoding="utf-8")
            (root / "d.py").write_text("x = 1\n", encoding="utf-8")
            p9 = _run_hook({
                "cwd": str(root),
                "tool_name": "Bash",
                "tool_input": {"command": "cp a.py b.py # first\ncp c.py d.py # second"},
            })
            self.assertEqual(p9.returncode, 0)
            self.assertIn("gamma.gamma(3)", p9.stdout)

            # 10) Higher-fd redirection `3>/dev/null` -> MUST NOT break destination detection of b.py
            p10 = _run_hook({
                "cwd": str(root),
                "tool_name": "Bash",
                "tool_input": {"command": "cp a.py b.py 3>/dev/null"},
            })
            self.assertEqual(p10.returncode, 0)
            self.assertIn("gamma.gamma(3)", p10.stdout)


if __name__ == "__main__":
    unittest.main()
