"""Baryon 2-point correlation function Wick contraction & PyQUDA code generator.

Interpolating operator:
    B_gamma(x) = eps_{abc} (q_a^T(x) Gamma_diq q_b(x)) (Gamma_c q_c(x))_gamma

Supports:
  - Positive (`P_plus = (I4 + Gt)/2`) and negative (`P_minus = (I4 - Gt)/2`) parity
    projectors as well as identity `I`/`I4`.
  - Independent sink and source diquark gammas (`diquark_gamma`, `diquark_gamma_src`),
    e.g., `C@Gx` / `Gx@C` as in Omega_c / Sigma_c benchmarks.
  - Non-trivial `c_gamma` (and `c_gamma_src`) acting on the third quark.
  - Strict Fermi-statistics check: detects identically-vanishing identical-flavor
    diquarks (e.g. `uu`, `dd`, `ss`, `cc` with antisymmetric `Cg5` or `C` where M^T = -M)
    and returns a structured error recommending `Cg1` (`C@gamma_x`).
"""

from __future__ import annotations

from typing import Any

from .gamma import (
    BASIS_VAR_INFO,
    GammaSpec,
    basis_def_lines,
    flavor_prop_var,
    normalize_flavor,
    parse_gamma,
)
from .wicklib.correlator import Correlator
from .wicklib.index import ColorIndex, SpinIndex
from .wicklib.operator import Diquark, Quark, SpinProjector
from .wicklib.quark import QuarkField

VALID_PROJECTORS = frozenset({"P_plus", "P_minus", "I", "I4"})


def _build_baryon_wick(
    qa: str,
    qb: str,
    qc: str,
    dg_spec: GammaSpec,
    cg_spec: GammaSpec,
    location: str,
):
    ci = ColorIndex.new()
    si = SpinIndex.new()
    diq = Diquark(QuarkField(qa), QuarkField(qb), dg_spec.gamma)
    spec = Quark(QuarkField(qc), cg_spec.gamma)
    return diq.at(location, ci) * spec.at(location, si, ci), si


def _build_projector(projector: str, si_src: SpinIndex, si_snk: SpinIndex) -> SpinProjector:
    if projector == "P_plus":
        return SpinProjector.P_plus(si_src, si_snk)
    if projector == "P_minus":
        return SpinProjector.P_minus(si_src, si_snk)
    if projector in ("I", "I4"):
        factors = [0.0] * 16
        factors[0] = 1.0
        return SpinProjector(factors, si_src, si_snk)
    raise ValueError(
        f"Unsupported projector {projector!r} for baryon_2pt. "
        "Supported values: 'P_plus', 'P_minus', 'I4'."
    )


def _projector_def_lines(projector: str) -> list[str]:
    if projector == "P_plus":
        return [
            "I4 = cp.eye(4, dtype=cp.complex128)",
            "Gt = cp.asarray(gamma.gamma(8), dtype=cp.complex128)",
            "Tmat = 0.5 * (I4 + Gt)  # P_plus",
        ]
    if projector == "P_minus":
        return [
            "I4 = cp.eye(4, dtype=cp.complex128)",
            "Gt = cp.asarray(gamma.gamma(8), dtype=cp.complex128)",
            "Tmat = 0.5 * (I4 - Gt)  # P_minus",
        ]
    return [
        "I4 = cp.eye(4, dtype=cp.complex128)",
        "Tmat = I4  # identity projector",
    ]


def generate_baryon_2pt(
    quark_a: str,
    quark_b: str,
    quark_c: str,
    diquark_gamma: str = "Cg5",
    diquark_gamma_src: str | None = None,
    c_gamma: str = "I4",
    c_gamma_src: str | None = None,
    projector: str = "P_plus",
) -> dict[str, Any]:
    """Generate validated PyQUDA einsum contraction code for a baryon 2pt function."""
    qa = normalize_flavor(quark_a, field_name="quark_a")
    qb = normalize_flavor(quark_b, field_name="quark_b")
    qc = normalize_flavor(quark_c, field_name="quark_c")

    if projector not in VALID_PROJECTORS:
        raise ValueError(
            f"Unknown projector {projector!r}. Supported values: 'P_plus', 'P_minus', 'I4'."
        )

    dg_snk = parse_gamma(diquark_gamma)
    dg_src = parse_gamma(diquark_gamma_src) if diquark_gamma_src is not None else dg_snk
    cg_snk = parse_gamma(c_gamma)
    cg_src = parse_gamma(c_gamma_src) if c_gamma_src is not None else cg_snk

    # CRITICAL Fermi-statistics check for identical-flavor diquarks:
    # eps_{abc} (q_a^T M q_b) = +eps_{abc} (q_a^T M^T q_b) because eps is antisymmetric
    # and Grassmann quark fields anticommute; hence if M^T = -M (such as Cg5 or C),
    # the identical-flavor diquark vanishes identically!
    if qa == qb:
        if dg_snk.is_antisymmetric:
            return {
                "ok": False,
                "error_code": "vanishing_identical_flavor_diquark",
                "error": (
                    f"Identical-flavor diquark ({qa}, {qb}) with antisymmetric diquark_gamma={dg_snk.raw!r} "
                    f"(M^T = -M) vanishes identically by Fermi statistics: "
                    f"eps_{{abc}} ({qa}_a^T {dg_snk.raw} {qb}_b) == 0."
                ),
                "recommendation": (
                    "Use a symmetric diquark gamma such as 'Cg1' (= C@gamma_x) for identical-flavor "
                    f"diquarks ({qa}{qb}), e.g. Sigma+/Sigma-/Omega_c0."
                ),
            }
        if dg_src.is_antisymmetric:
            return {
                "ok": False,
                "error_code": "vanishing_identical_flavor_diquark",
                "error": (
                    f"Identical-flavor diquark ({qa}, {qb}) with antisymmetric diquark_gamma_src={dg_src.raw!r} "
                    f"(M^T = -M) vanishes identically by Fermi statistics."
                ),
                "recommendation": (
                    "Use a symmetric diquark gamma such as 'Cg1' (= C@gamma_x) or 'g1C' (= gamma_x@C)."
                ),
            }

    w_snk, si_snk = _build_baryon_wick(qa, qb, qc, dg_snk, cg_snk, "x")
    w_src, si_src = _build_baryon_wick(qa, qb, qc, dg_src, cg_src, "y")
    proj_op = _build_projector(projector, si_src, si_snk)

    corr = Correlator(proj_op * w_snk * w_src.adjoint())
    corr.simplify(degenerate=True)

    if not corr.terms:
        return {
            "ok": False,
            "error": "No non-zero Wick contraction terms generated for baryon_2pt.",
        }

    used_basis: set[int] = set()
    topos: dict[str, Any] = {}
    term_exprs: list[tuple[int, str]] = []

    for idx_t, term in enumerate(corr.terms):
        fac, raw_subs, raw_ops = term.to_einsum()
        subs_parts = [p.strip() for p in raw_subs.split("->")[0].split(",") if p.strip()]
        pyq_ops: list[str] = []
        pyq_subs: list[str] = []
        prop_args: list[dict[str, Any]] = []

        for sub, op in zip(subs_parts, raw_ops):
            if op == "epsilon":
                pyq_ops.append("epsilon")
                pyq_subs.append(sub)
            elif op == "projector":
                pyq_ops.append("Tmat")
                pyq_subs.append(sub)
            elif op.startswith("gamma("):
                g_idx = int(op[6:-1])
                used_basis.add(g_idx)
                pyq_ops.append(BASIS_VAR_INFO[g_idx][0])
                pyq_subs.append(sub)
            elif op.startswith("propag_"):
                flav = op.split("_")[1]
                pvar = flavor_prop_var(flav)
                pyq_ops.append(f"{pvar}.data")
                pyq_subs.append(sub.replace("...", "wtzyx"))
                prop_args.append({"var": pvar, "dag": False})
            else:
                raise ValueError(f"Unexpected wicklib operand in baryon_2pt: {op!r}")

        sign_val = int(round(fac.real if isinstance(fac, complex) else fac))
        final_subs = ", ".join(pyq_subs) + " -> t"
        topos[f"2pt_topo{idx_t}"] = {
            "einsum": final_subs,
            "sign": sign_val,
            "operands": pyq_ops,
            "args": prop_args,
        }
        term_exprs.append((sign_val, f"contract('{final_subs}', {', '.join(pyq_ops)})"))

    # Avoid re-defining I4 / Gt if already emitted by projector lines
    already_defined = {0, 8} if projector in ("P_plus", "P_minus") else {0}
    extra_basis = [idx for idx in sorted(used_basis) if idx not in already_defined]

    lines = [
        f"# Baryon 2pt: eps_{{abc}} ({qa}^T {dg_snk.raw} {qb}) ({cg_snk.raw} {qc}), projector={projector}",
        "",
        "epsilon = cp.zeros((3, 3, 3), dtype=cp.complex128)",
        "epsilon[0, 1, 2] = epsilon[1, 2, 0] = epsilon[2, 0, 1] = 1.0",
        "epsilon[2, 1, 0] = epsilon[1, 0, 2] = epsilon[0, 2, 1] = -1.0",
        "",
        *_projector_def_lines(projector),
        *basis_def_lines(extra_basis),
        "",
    ]

    if len(term_exprs) == 1:
        sgn, call = term_exprs[0]
        prefix = "" if sgn == 1 else ("-" if sgn == -1 else f"{sgn} * ")
        lines.append(f"c2_local = {prefix}{call}")
    else:
        lines.append("c2_local = (")
        for idx_t, (sgn, call) in enumerate(term_exprs):
            if sgn == 1:
                prefix = "+ " if idx_t > 0 else "  "
            elif sgn == -1:
                prefix = "- "
            else:
                prefix = f"+ ({sgn}) * " if idx_t > 0 else f"({sgn}) * "
            lines.append(f"    {prefix}{call}")
        lines.append(")")

    code = "\n".join(lines) + "\n"
    compile(code, "<baryon_2pt>", "exec")

    return {
        "ok": True,
        "einsum_type": "baryon_2pt",
        "quarks": [qa, qb, qc],
        "diquark_gamma_snk": dg_snk.raw,
        "diquark_gamma_src": dg_src.raw,
        "c_gamma_snk": cg_snk.raw,
        "c_gamma_src": cg_src.raw,
        "projector": projector,
        "n_topologies": len(topos),
        "topologies": topos,
        "code": code,
    }
