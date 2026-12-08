"""Self-contained Lattice QCD PyQUDA physics contraction & verification toolkit."""

from __future__ import annotations

from .baryon_2pt import generate_baryon_2pt
from .baryon_3pt import generate_baryon_3pt
from .gamma import BASIS_VAR_INFO, GammaSpec, degrand_rossi_matrix, parse_gamma
from .lime_probe import probe_gauge_header
from .meson_2pt import generate_meson_2pt
from .meson_3pt import generate_meson_3pt
from .multi_hadron import generate_multi_hadron_2pt
from .presets import get_ensemble_preset
from .slurm import render_slurm_script
from .static_check import (
    analyze_bundle_static,
    analyze_pyquda_usage,
    analyze_python_static,
    analyze_shell_static,
    verify_lqcd_script,
)

__all__ = [
    "BASIS_VAR_INFO",
    "GammaSpec",
    "degrand_rossi_matrix",
    "parse_gamma",
    "generate_meson_2pt",
    "generate_baryon_2pt",
    "generate_meson_3pt",
    "generate_baryon_3pt",
    "generate_multi_hadron_2pt",
    "get_ensemble_preset",
    "render_slurm_script",
    "probe_gauge_header",
    "verify_lqcd_script",
    "analyze_bundle_static",
    "analyze_python_static",
    "analyze_pyquda_usage",
    "analyze_shell_static",
]
