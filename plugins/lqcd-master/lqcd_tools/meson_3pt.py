"""Meson 3-point correlation function Wick contraction & PyQUDA code generator.

Conventions verified against `benchmark/3pt_meson/standard/benchmark.py`:
  - Correlator: <O_snk(x) J(z) O_src^dag(y)>
      O_snk = bar(snk_antiquark) Gamma_snk snk_quark
      O_src = bar(src_antiquark) Gamma_src src_quark
      J     = bar(current_antiquark) Gamma_cur current_quark
  - STRICT ONE-DAGGER sequential-source pattern (NO dagger on sink block B!):
      Case 1 (antiquark spectator, standard B->D, D->K, D->pi, Ds->phi, Bc->J/psi):
        Gamma_snk_bar = G5 @ Gamma_snk.conj().T @ G5
        Gamma_src_bar = G5 @ (-Gt @ Gamma_src.conj().T @ Gt).conj().T @ G5
          (simplifies identically to G5 @ Gamma_src.conj().T @ G5 when -Gamma_src^D == Gamma_src,
           which holds for G5, Gx, Gy, Gz, GxG5, GyG5, GzG5)
        B = Gamma_snk_bar @ S_spec(x, y) @ Gamma_src_bar    # NO dagger on B!
        src_seq = source.sequential12(B, tseq)
        with dirac_seq.useGauge(gauge_stout):
            prop_seq = core.invertPropagator(dirac_seq, src_seq)
        prop_seq_dag = G5 @ prop_seq.dag @ G5
        C3 = Tr[ prop_seq_dag @ Gamma_cur @ S_fwd ]
      Case 2 (quark spectator, e.g. bar(b) G5 u -> bar(c) G5 u via bar(b) G_cur c):
        B = Gamma_snk @ S_spec(x, y) @ (-Gt @ Gamma_src.conj().T @ Gt)
        src_seq = source.sequential12(B, tseq)
        with dirac_seq.useGauge(gauge_stout):
            prop_seq = core.invertPropagator(dirac_seq, src_seq)
        prop_fwd_dag = G5 @ S_fwd.dag @ G5
        C3 = Tr[ prop_seq @ prop_fwd_dag @ Gamma_cur ]
"""

from __future__ import annotations

from typing import Any

from .gamma import (
    GammaSpec,
    flavor_dirac_var,
    flavor_prop_var,
    normalize_flavor,
    parse_gamma,
    validate_tseq,
)
from .wicklib.correlator import Correlator
from .wicklib.operator import QuarkBilinear
from .wicklib.quark import QuarkField


def _is_disconnected(ops: list[str]) -> bool:
    for op in ops:
        if op.startswith("propag_"):
            parts = op.split("_")
            if len(parts) >= 4 and parts[2] == parts[3]:
                return True
    return False


def _classify_meson_3pt_term(ops: list[str]) -> dict[str, str] | None:
    """Inspect wicklib propagator edges to classify antiquark- vs quark-spectator topology."""
    edges: dict[tuple[str, str], str] = {}
    for op in ops:
        if op.startswith("propag_"):
            parts = op.split("_")
            if len(parts) >= 4:
                flav, snk, src = parts[1], parts[2], parts[3]
                edges[(snk, src)] = flav

    # Antiquark spectator: S_spec(y, x), S_seq(x, z), S_fwd(z, y)
    if ("y", "x") in edges and ("x", "z") in edges and ("z", "y") in edges:
        return {
            "mode": "antiquark_spectator",
            "spectator": edges[("y", "x")],
            "sequential": edges[("x", "z")],
            "forward": edges[("z", "y")],
        }
    # Quark spectator: S_spec(x, y), S_seq(z, x), S_fwd(y, z)
    if ("x", "y") in edges and ("z", "x") in edges and ("y", "z") in edges:
        return {
            "mode": "quark_spectator",
            "spectator": edges[("x", "y")],
            "sequential": edges[("z", "x")],
            "forward": edges[("y", "z")],
        }
    return None


def _gamma_assign_line(var_name: str, spec: GammaSpec) -> str:
    return f"{var_name} = cp.asarray({spec.pyquda_expr}, dtype=cp.complex128)  # {spec.raw}"


def _neg_dirac_adj_equals_self(spec: GammaSpec) -> bool:
    """True when -Gt @ Gamma^dag @ Gt == +Gamma (true for G5, Gx, Gy, Gz, GxG5, GyG5, GzG5)."""
    d = spec.gamma.D
    return d.index == spec.gamma.index and d.factor == -spec.gamma.factor


def generate_meson_3pt(
    src_antiquark: str,
    src_quark: str,
    snk_antiquark: str,
    snk_quark: str,
    current_antiquark: str,
    current_quark: str,
    gamma_snk: str = "gamma5",
    gamma_src: str = "gamma5",
    gamma_cur: str = "gamma1",
    tseq: int | str = 8,
    *,
    connected_only: bool = True,
) -> dict[str, Any]:
    """Generate validated PyQUDA sequential-source code for a meson 3pt function."""
    src_anti = normalize_flavor(src_antiquark, field_name="src_antiquark")
    src_q = normalize_flavor(src_quark, field_name="src_quark")
    snk_anti = normalize_flavor(snk_antiquark, field_name="snk_antiquark")
    snk_q = normalize_flavor(snk_quark, field_name="snk_quark")
    cur_anti = normalize_flavor(current_antiquark, field_name="current_antiquark")
    cur_q = normalize_flavor(current_quark, field_name="current_quark")

    snk_spec = parse_gamma(gamma_snk)
    src_spec = parse_gamma(gamma_src)
    cur_spec = parse_gamma(gamma_cur)

    # Validate tseq (absolute global sink timeslice passed to source.sequential12)
    tseq_expr = validate_tseq(tseq)

    # First-principles Wick contraction
    w_snk = QuarkBilinear(QuarkField(snk_anti), QuarkField(snk_q), snk_spec.gamma).at("x")
    w_src = QuarkBilinear(QuarkField(src_anti), QuarkField(src_q), src_spec.gamma).at("y")
    w_cur = QuarkBilinear(QuarkField(cur_anti), QuarkField(cur_q), cur_spec.gamma).at("z")

    try:
        corr = Correlator(w_snk * w_cur * w_src.adjoint())
        corr.simplify(degenerate=False)
    except ValueError as exc:
        return {
            "ok": False,
            "error": (
                f"Flavor conservation violated in meson_3pt: {exc}. "
                f"Got src=bar({src_anti}){src_q}, snk=bar({snk_anti}){snk_q}, "
                f"current=bar({cur_anti}){cur_q}. "
                "Remember: for transition q_in -> q_out, current = bar(q_out) Gamma q_in "
                "(so current_antiquark=q_out, current_quark=q_in)."
            ),
        }

    topologies: list[dict[str, str]] = []
    disconnected_omitted = False
    for term in corr.terms:
        _, _, ops = term.to_einsum()
        if _is_disconnected(ops):
            if connected_only:
                disconnected_omitted = True
                continue
            return {
                "ok": False,
                "error_code": "unsupported_disconnected_diagrams",
                "error": (
                    f"meson_3pt for src=bar({src_anti}){src_q} -> snk=bar({snk_anti}){snk_q} "
                    f"via bar({cur_anti}){cur_q} contains disconnected quark-loop diagrams, "
                    "which require all-to-all/stochastic loop estimators not emitted by this "
                    "sequential-source generator. Pass connected_only=True for the connected 3pt correlator."
                ),
            }
        info = _classify_meson_3pt_term(ops)
        if info is not None:
            topologies.append(info)

    if not topologies:
        return {
            "ok": False,
            "error": (
                "No connected Wick contraction topology found for meson_3pt with "
                f"src=bar({src_anti}){src_q}, snk=bar({snk_anti}){snk_q}, "
                f"current=bar({cur_anti}){cur_q}. "
                "Verify spectator flavor matches between source and sink, and that "
                "current_antiquark is the outgoing flavor (q_out) while current_quark is the incoming flavor (q_in)."
            ),
        }

    # Check if we need Gt for general Gamma_src^D
    use_simple_src_bar = _neg_dirac_adj_equals_self(src_spec)
    needs_gt = not use_simple_src_bar or any(t["mode"] == "quark_spectator" for t in topologies)

    lines: list[str] = [
        "# ═══════════════════════════════════════════════════════",
        f"# Meson 3pt (ONE-DAGGER sequential source): "
        f"bar({src_anti}) {src_spec.raw} {src_q} -> bar({snk_anti}) {snk_spec.raw} {snk_q}",
        f"#   Current: bar({cur_anti}) {cur_spec.raw} {cur_q}, absolute global sink timeslice t_sink = {tseq_expr}",
        f"#   Connected topologies: {len(topologies)} ({', '.join(t['mode'] for t in topologies)})",
    ]
    if disconnected_omitted:
        lines.append("#   Disconnected quark-loop diagram(s) omitted (connected_only=True).")
    modes = {t["mode"] for t in topologies}
    if modes == {"quark_spectator"}:
        dagger_note = (
            "#   CRITICAL: Meson 3pt (quark-spectator) uses ONE dagger "
            "(on forward antiquark prop_fwd ONLY — NO dagger on prop_seq or sink block B!)."
        )
    elif modes == {"antiquark_spectator"}:
        dagger_note = (
            "#   CRITICAL: Meson 3pt (antiquark-spectator) uses ONE dagger "
            "(on prop_seq ONLY — NO dagger on sink block B!)."
        )
    else:
        dagger_note = (
            "#   CRITICAL: Meson 3pt uses ONE dagger per topology "
            "(on prop_seq for antiquark-spectator, on forward antiquark prop_fwd for quark-spectator; NEVER on B!)."
        )
    lines.extend(
        [
            dagger_note,
            "# ═══════════════════════════════════════════════════════",
            "",
            "G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)",
        ]
    )
    if needs_gt:
        lines.append("Gt = cp.asarray(gamma.gamma(8), dtype=cp.complex128)")
    lines.extend(
        [
            _gamma_assign_line("Gamma_snk", snk_spec),
            _gamma_assign_line("Gamma_src", src_spec),
            _gamma_assign_line("Gamma_cur", cur_spec),
            "",
        ]
    )

    multi = len(topologies) > 1
    contrib_vars: list[str] = []

    for idx_t, topo in enumerate(topologies):
        mode = topo["mode"]
        spec_f = topo["spectator"]
        seq_f = topo["sequential"]
        fwd_f = topo["forward"]
        prop_spec = flavor_prop_var(spec_f)
        prop_fwd = flavor_prop_var(fwd_f)
        dirac_seq = flavor_dirac_var(seq_f)
        sfx = f"_{idx_t}" if multi else ""
        local_var = f"three_pt_local{sfx}"
        contrib_vars.append(local_var)

        if mode == "antiquark_spectator":
            lines.append(
                f"# --- Topology {idx_t + 1}: antiquark spectator ({spec_f} -> {prop_spec}), "
                f"sequential ({seq_f} -> {dirac_seq}), forward ({fwd_f} -> {prop_fwd}) ---"
            )
            lines.append("Gamma_snk_bar = G5 @ Gamma_snk.conj().T @ G5")
            if use_simple_src_bar:
                lines.append("Gamma_src_bar = G5 @ Gamma_src.conj().T @ G5")
            else:
                lines.append(
                    "Gamma_src_eff = -Gt @ Gamma_src.conj().T @ Gt  # -Gamma_src^D"
                )
                lines.append("Gamma_src_bar = G5 @ Gamma_src_eff.conj().T @ G5")
            lines.extend(
                [
                    "",
                    f"# Step 1: Sink block B = Gamma_snk_bar @ {prop_spec} @ Gamma_src_bar (NO dagger on B!)",
                    f"B{sfx} = core.LatticePropagator(latt_info)",
                    f"B{sfx}.data = contract(",
                    '    "AB, wtzyxBCba, CD -> wtzyxADba",',
                    f"    Gamma_snk_bar, {prop_spec}.data, Gamma_src_bar,",
                    ")",
                    "",
                    "# Step 2: Sequential source and inversion",
                    f"src_seq{sfx} = source.sequential12(B{sfx}, {tseq_expr})",
                    f"with {dirac_seq}.useGauge(gauge_stout):",
                    f"    prop_seq{sfx} = core.invertPropagator({dirac_seq}, src_seq{sfx})",
                    "",
                    "# Step 3: Single G5-dagger on prop_seq and current contraction",
                    f"prop_seq_dag{sfx} = core.LatticePropagator(latt_info)",
                    f"prop_seq_dag{sfx}.data = contract(",
                    '    "AB, wtzyxCBab, CD -> wtzyxADba",',
                    f"    G5, prop_seq{sfx}.data.conj(), G5,",
                    ")",
                    f"{local_var} = contract(",
                    '    "wtzyxABba, BC, wtzyxCAab -> t",',
                    f"    prop_seq_dag{sfx}.data, Gamma_cur, {prop_fwd}.data,",
                    ")",
                    "",
                ]
            )
        else:
            # Quark-spectator topology:
            # B = Gamma_snk @ S_spec(x, y) @ (-Gamma_src^D)  (NO dagger on B!)
            # prop_seq = S_seq(z, x) @ B(x)
            # prop_fwd_dag = G5 @ S_fwd(z, y)^dag @ G5 = S_fwd(y, z)
            # C3 = Tr[ prop_seq @ prop_fwd_dag @ Gamma_cur ]
            lines.append(
                f"# --- Topology {idx_t + 1}: quark spectator ({spec_f} -> {prop_spec}), "
                f"sequential ({seq_f} -> {dirac_seq}), forward ({fwd_f} -> {prop_fwd}) ---"
            )
            lines.append(
                "Gamma_src_eff = -Gt @ Gamma_src.conj().T @ Gt  # -Gamma_src^D"
            )
            lines.extend(
                [
                    "",
                    f"# Step 1: Sink block B = Gamma_snk @ {prop_spec} @ Gamma_src_eff (NO dagger on B!)",
                    f"B{sfx} = core.LatticePropagator(latt_info)",
                    f"B{sfx}.data = contract(",
                    '    "AB, wtzyxBCba, CD -> wtzyxADba",',
                    f"    Gamma_snk, {prop_spec}.data, Gamma_src_eff,",
                    ")",
                    "",
                    "# Step 2: Sequential source and inversion",
                    f"src_seq{sfx} = source.sequential12(B{sfx}, {tseq_expr})",
                    f"with {dirac_seq}.useGauge(gauge_stout):",
                    f"    prop_seq{sfx} = core.invertPropagator({dirac_seq}, src_seq{sfx})",
                    "",
                    "# Step 3: Single G5-dagger on forward antiquark propagator and current contraction",
                    f"prop_fwd_dag{sfx} = core.LatticePropagator(latt_info)",
                    f"prop_fwd_dag{sfx}.data = contract(",
                    '    "AB, wtzyxCBab, CD -> wtzyxADba",',
                    f"    G5, {prop_fwd}.data.conj(), G5,",
                    ")",
                    f"{local_var} = contract(",
                    '    "wtzyxABab, wtzyxBCba, CA -> t",',
                    f"    prop_seq{sfx}.data, prop_fwd_dag{sfx}.data, Gamma_cur,",
                    ")",
                    "",
                ]
            )

    if multi:
        lines.append(f"three_pt_local = {' + '.join(contrib_vars)}")
    lines.extend(
        [
            "# Step 4: MPI gather (convert CuPy -> NumPy with .get() first!)",
            "C3_t = core.gatherLattice(three_pt_local.get(), [0, -1, -1, -1])",
        ]
    )

    code = "\n".join(lines) + "\n"
    compile(code, "<meson_3pt>", "exec")

    return {
        "ok": True,
        "einsum_type": "meson_3pt",
        "topologies": topologies,
        "n_topologies": len(topologies),
        "disconnected_omitted": disconnected_omitted,
        "tseq": tseq_expr,
        "gamma_snk": snk_spec.raw,
        "gamma_src": src_spec.raw,
        "gamma_cur": cur_spec.raw,
        "code": code,
    }
