"""Meson 2-point correlation function Wick contraction & PyQUDA code generator.

Conventions verified against `benchmark/2pt_local/standard/benchmark.py` and
`benchmark/2pt_nonlocal/standard/benchmark.py`:
  - Operator: O(x) = q_bar(antiquark) @ Gamma @ q(quark)
  - Connected correlator:
      <O_snk(x) O_src^dag(y)>_conn
        = -Tr[ S_anti(y, x) Gamma_snk S_quark(x, y) Gamma_src^D ]
        = +Tr[ S_anti(x, y)^dag (G5 @ Gamma_snk) S_quark(x, y) (-Gamma_src^D @ G5) ]
    where Gamma^D = Gt @ Gamma^dag @ Gt.
  - For pion/kaon (Gamma_snk = Gamma_src = G5):
      +contract('wtzyxBAba, wtzyxBAba -> t', prop_anti.data.conj(), prop_quark.data)
  - For vector mesons averaged over spatial polarizations:
      uses [gamma(1), gamma(2), gamma(4)] (NEVER gamma(3) = g1 @ g2!).
  - For nonlocal=True:
      applies spatial Wilson-line shift to the QUARK propagator (`prop_<q>_shift`),
      keeping the antiquark propagator unshifted (`prop_<anti>.data.conj()`).
"""

from __future__ import annotations

from typing import Any

from .gamma import (
    BASIS_VAR_INFO,
    VECTOR_AVG_ALIASES,
    GammaSpec,
    basis_def_lines,
    flavor_prop_var,
    normalize_flavor,
    parse_gamma,
)
from .wicklib.correlator import Correlator
from .wicklib.gamma import GAMMA_5
from .wicklib.operator import QuarkBilinear
from .wicklib.quark import QuarkField


def _is_vector_avg(val: Any) -> bool:
    if isinstance(val, str):
        if any(ch in val for ch in ("\r", "\n", "\x00")):
            raise ValueError(f"Gamma specification must be single-line without CR/LF: {val!r}")
        return val.strip().lower() in VECTOR_AVG_ALIASES
    return False


def _is_disconnected_term(ops: list[str]) -> bool:
    for op in ops:
        if op.startswith("propag_"):
            base = op[:-7] if op.endswith(".conj()") else op
            parts = base.split("_")
            if len(parts) >= 4 and parts[2] == parts[3]:
                return True
    return False


def _format_gamma_ins_expr(g_spec: GammaSpec, var_expr: str) -> str:
    return var_expr


def generate_meson_2pt(
    antiquark: str,
    quark: str,
    gamma_snk: str | list[str] = "gamma5",
    gamma_src: str | list[str] = "gamma5",
    *,
    nonlocal_shift: bool = False,
    connected_only: bool = True,
) -> dict[str, Any]:
    """Generate validated PyQUDA einsum contraction code for a meson 2pt function."""
    anti_f = normalize_flavor(antiquark, field_name="antiquark")
    quark_f = normalize_flavor(quark, field_name="quark")

    prop_anti = flavor_prop_var(anti_f)
    prop_quark_base = flavor_prop_var(quark_f)
    prop_quark = f"{prop_quark_base}_shift" if nonlocal_shift else prop_quark_base

    # Handle vector polarization averaging or explicit gamma lists
    if (
        _is_vector_avg(gamma_snk)
        or _is_vector_avg(gamma_src)
        or isinstance(gamma_snk, list)
        or isinstance(gamma_src, list)
    ):
        return _generate_meson_2pt_averaged(
            anti_f=anti_f,
            quark_f=quark_f,
            prop_anti=prop_anti,
            prop_quark=prop_quark,
            gamma_snk=gamma_snk,
            gamma_src=gamma_src,
            nonlocal_shift=nonlocal_shift,
            connected_only=connected_only,
        )

    snk_spec = parse_gamma(gamma_snk)
    src_spec = parse_gamma(gamma_src)

    # First-principles Wick contraction with gamma5-hermiticity on backward edges
    w_snk = QuarkBilinear(QuarkField(anti_f), QuarkField(quark_f), snk_spec.gamma).at("x")
    w_src = QuarkBilinear(QuarkField(anti_f), QuarkField(quark_f), src_spec.gamma).at("y")
    corr = Correlator(w_snk * w_src.adjoint())
    corr.simplify(degenerate=True, order=["x", "y"])

    disconnected_omitted = False
    used_basis: set[int] = set()
    terms_info: list[dict[str, Any]] = []
    expr_lines: list[str] = []

    for term in corr.terms:
        fac, raw_subs, raw_ops = term.to_einsum()
        is_disc = _is_disconnected_term(raw_ops)
        if is_disc:
            if connected_only:
                disconnected_omitted = True
                continue
            return {
                "ok": False,
                "error_code": "unsupported_disconnected_diagrams",
                "error": (
                    f"meson_2pt for flavor-diagonal bar({anti_f}) {quark_f} contains a disconnected "
                    "quark-loop diagram, which requires all-to-all/stochastic loop estimators not "
                    "emitted by this point-source generator. Pass connected_only=True for the "
                    "connected correlator, or use generate_multi_hadron_2pt with explicit loop inputs."
                ),
            }

        subs_parts = [p.strip() for p in raw_subs.split("->")[0].split(",") if p.strip()]
        pyq_ops: list[str] = []
        pyq_subs: list[str] = []

        for sub, op in zip(subs_parts, raw_ops):
            if op.startswith("gamma("):
                idx = int(op[6:-1])
                used_basis.add(idx)
                pyq_ops.append(BASIS_VAR_INFO[idx][0])
                pyq_subs.append(sub)
            elif op.startswith("propag_"):
                is_conj = op.endswith(".conj()")
                base = op[:-7] if is_conj else op
                parts = base.split("_")
                flav = parts[1]
                snk_loc, src_loc = parts[2], parts[3]
                if snk_loc == src_loc:
                    pvar = f"{flavor_prop_var(flav)}_{snk_loc}_{src_loc}.data"
                elif is_conj:
                    pvar = f"{prop_anti}.data.conj()"
                else:
                    pvar = f"{prop_quark}.data"
                pyq_ops.append(pvar)
                pyq_subs.append(sub.replace("...", "wtzyx"))
            else:
                raise ValueError(f"Unexpected wicklib operand in meson_2pt: {op!r}")

        sign_val = int(round(fac.real if isinstance(fac, complex) else fac))
        final_subs = ", ".join(pyq_subs) + " -> t"
        terms_info.append(
            {
                "sign": sign_val,
                "subs": final_subs,
                "operands": pyq_ops,
                "disconnected": is_disc,
            }
        )

        call = f"contract('{final_subs}', {', '.join(pyq_ops)})"
        if is_disc:
            prefix = "-" if sign_val < 0 else ("" if sign_val == 1 else f"{sign_val} * ")
            expr_lines.append(f"# [DISCONNECTED] {prefix}{call}")
        else:
            if sign_val == 1:
                expr_lines.append(call)
            elif sign_val == -1:
                expr_lines.append(f"-{call}")
            else:
                expr_lines.append(f"{sign_val} * {call}")

    if not terms_info:
        return {
            "ok": False,
            "error": "No valid Wick contraction terms generated for meson_2pt.",
        }

    # Build clean executable Python snippet
    header_lines = [
        f"# Meson 2pt ({'nonlocal' if nonlocal_shift else 'local'}): "
        f"<(bar({anti_f}) {snk_spec.raw} {quark_f}) (bar({anti_f}) {src_spec.raw} {quark_f})^dag>",
        f"# Convention: -Tr[S_{anti_f}^dag (G5 @ Gamma_snk) S_{quark_f} (Gamma_src^D @ G5)] "
        "= +Tr[S_anti^dag (G5 @ Gamma_snk) S_q (-Gamma_src^D @ G5)]",
    ]
    if nonlocal_shift:
        header_lines.append(
            f"# Nonlocal shift: apply covDev along Z (unsmeared gauge_raw) to quark propagator {prop_quark_base} -> {prop_quark}; "
            f"do NOT shift antiquark propagator {prop_anti}."
        )
    if disconnected_omitted:
        header_lines.append(
            f"# Connected diagram only (disconnected {anti_f}-loop omitted by default)."
        )

    def_lines = basis_def_lines(used_basis)
    code_parts: list[str] = list(header_lines)
    if def_lines:
        code_parts.append("")
        code_parts.extend(def_lines)
    code_parts.append("")
    if len(expr_lines) == 1:
        code_parts.append(f"c2_local = {expr_lines[0]}")
    else:
        connected_exprs = [ln for ln in expr_lines if not ln.startswith("#")]
        disc_comments = [ln for ln in expr_lines if ln.startswith("#")]
        if len(connected_exprs) == 1:
            code_parts.append(f"c2_local = {connected_exprs[0]}")
        else:
            code_parts.append("c2_local = (")
            for idx_e, ln in enumerate(connected_exprs):
                if idx_e == 0:
                    code_parts.append(f"    {ln}")
                elif ln.startswith("-"):
                    code_parts.append(f"    {ln}")
                else:
                    code_parts.append(f"    + {ln}")
            code_parts.append(")")
        code_parts.extend(disc_comments)

    code = "\n".join(code_parts) + "\n"
    compile(code, "<meson_2pt>", "exec")

    return {
        "ok": True,
        "einsum_type": "meson_2pt",
        "antiquark": anti_f,
        "quark": quark_f,
        "gamma_snk": snk_spec.raw,
        "gamma_src": src_spec.raw,
        "gamma_snk_bitmask": snk_spec.index,
        "gamma_src_bitmask": src_spec.index,
        "nonlocal": bool(nonlocal_shift),
        "connected_only": bool(connected_only),
        "disconnected_omitted": disconnected_omitted,
        "n_terms": len(terms_info),
        "terms": terms_info,
        "code": code,
    }


def _generate_meson_2pt_averaged(
    *,
    anti_f: str,
    quark_f: str,
    prop_anti: str,
    prop_quark: str,
    gamma_snk: str | list[str],
    gamma_src: str | list[str],
    nonlocal_shift: bool,
    connected_only: bool,
) -> dict[str, Any]:
    """Generate polarization-averaged meson 2pt code (e.g. rho, J/psi, D*, D_s*)."""
    default_vec = ["gamma_x", "gamma_y", "gamma_z"]
    if _is_vector_avg(gamma_snk):
        snk_list = list(default_vec)
    elif isinstance(gamma_snk, list):
        snk_list = list(gamma_snk)
    else:
        snk_list = [str(gamma_snk)]

    if _is_vector_avg(gamma_src):
        src_list = list(default_vec)
    elif isinstance(gamma_src, list):
        src_list = list(gamma_src)
    else:
        src_list = [str(gamma_src)]

    if len(snk_list) == 1 and len(src_list) > 1:
        snk_list = snk_list * len(src_list)
    elif len(src_list) == 1 and len(snk_list) > 1:
        src_list = src_list * len(snk_list)
    elif len(snk_list) != len(src_list):
        raise ValueError(
            f"Mismatched polarization list lengths: gamma_snk ({len(snk_list)}) vs gamma_src ({len(src_list)})"
        )
    if not snk_list:
        raise ValueError("Gamma polarization list must not be empty.")

    snk_specs = [parse_gamma(g) for g in snk_list]
    src_specs = [parse_gamma(g) for g in src_list]

    # Check if diagonal spatial vector averaging [g1, g2, g3]
    is_standard_spatial_vec = (
        [s.index for s in snk_specs] == [1, 2, 4]
        and [s.index for s in src_specs] == [1, 2, 4]
        and all(s.factor == 1 for s in snk_specs + src_specs)
    )

    if anti_f == quark_f and not connected_only:
        return {
            "ok": False,
            "error_code": "unsupported_disconnected_diagrams",
            "error": (
                f"Polarization-averaged meson_2pt for flavor-diagonal bar({anti_f}) {quark_f} "
                "contains disconnected quark-loop diagrams requiring all-to-all/stochastic loop "
                "estimators. Pass connected_only=True for the connected correlator."
            ),
        }

    disconnected_omitted = anti_f == quark_f and connected_only

    if is_standard_spatial_vec:
        subs = "wtzyxBAba, BC, wtzyxCDba, DA -> t"
        lines = [
            f"# Meson 2pt ({'nonlocal' if nonlocal_shift else 'local'}) spatial-vector average: "
            f"bar({anti_f}) gamma_i {quark_f}, i in {{x, y, z}}",
            "# CRITICAL: gamma_z is gamma.gamma(4), NEVER gamma.gamma(3) (= g1 @ g2)!",
        ]
        if nonlocal_shift:
            lines.append(
                f"# Nonlocal shift: apply covDev along Z (unsmeared gauge_raw) to quark propagator "
                f"{prop_quark}; do NOT shift antiquark propagator {prop_anti}."
            )
        if disconnected_omitted:
            lines.append(
                f"# Connected diagram only (disconnected {anti_f}-loop omitted by default)."
            )
        lines.extend(
            [
                "",
                "G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)",
                "Gx = cp.asarray(gamma.gamma(1), dtype=cp.complex128)",
                "Gy = cp.asarray(gamma.gamma(2), dtype=cp.complex128)",
                "Gz = cp.asarray(gamma.gamma(4), dtype=cp.complex128)",
                "vector_gamma_list = [Gx, Gy, Gz]",
                "",
                "c2_local = 0",
                "for gamma_i in vector_gamma_list:",
                "    c2_local += contract(",
                f"        '{subs}',",
                f"        {prop_anti}.data.conj(),",
                "        G5 @ gamma_i,",
                f"        {prop_quark}.data,",
                "        gamma_i.conj().T @ G5,",
                "    )",
                "c2_local /= len(vector_gamma_list)",
            ]
        )
        code = "\n".join(lines) + "\n"
        compile(code, "<meson_2pt_vector>", "exec")
        return {
            "ok": True,
            "einsum_type": "meson_2pt",
            "antiquark": anti_f,
            "quark": quark_f,
            "gamma_snk": snk_list,
            "gamma_src": src_list,
            "averaged": True,
            "nonlocal": bool(nonlocal_shift),
            "connected_only": bool(connected_only),
            "disconnected_omitted": disconnected_omitted,
            "n_terms": len(snk_list),
            "terms": [
                {
                    "sign": 1,
                    "subs": subs,
                    "operands": [
                        f"{prop_anti}.data.conj()",
                        "G5 @ gamma_i",
                        f"{prop_quark}.data",
                        "gamma_i.conj().T @ G5",
                    ],
                }
            ],
            "code": code,
        }

    # General list averaging: compute each polarization term via generate_meson_2pt
    used_basis: set[int] = set()
    per_pol_terms: list[dict[str, Any]] = []
    acc_lines: list[str] = []
    for g_snk_s, g_src_s in zip(snk_list, src_list):
        sub_res = generate_meson_2pt(
            anti_f,
            quark_f,
            gamma_snk=g_snk_s,
            gamma_src=g_src_s,
            nonlocal_shift=nonlocal_shift,
            connected_only=connected_only,
        )
        if not sub_res.get("ok"):
            return sub_res
        for t in sub_res["terms"]:
            if t.get("disconnected"):
                continue
            per_pol_terms.append(t)
            for op in t["operands"]:
                for idx_b, (bvar, _) in BASIS_VAR_INFO.items():
                    if op == bvar:
                        used_basis.add(idx_b)
            sign_val = t["sign"]
            call = f"contract('{t['subs']}', {', '.join(t['operands'])})"
            if sign_val == 1:
                acc_lines.append(f"c2_local += {call}")
            elif sign_val == -1:
                acc_lines.append(f"c2_local -= {call}")
            else:
                acc_lines.append(f"c2_local += ({sign_val}) * {call}")

    lines = [
        f"# Meson 2pt ({'nonlocal' if nonlocal_shift else 'local'}) averaged over {len(snk_list)} polarizations",
    ]
    def_lines = basis_def_lines(used_basis)
    if def_lines:
        lines.append("")
        lines.extend(def_lines)
    lines.append("")
    lines.append("c2_local = 0")
    lines.extend(acc_lines)
    lines.append(f"c2_local /= {len(snk_list)}")
    code = "\n".join(lines) + "\n"
    compile(code, "<meson_2pt_avg>", "exec")
    return {
        "ok": True,
        "einsum_type": "meson_2pt",
        "antiquark": anti_f,
        "quark": quark_f,
        "gamma_snk": snk_list,
        "gamma_src": src_list,
        "averaged": True,
        "nonlocal": bool(nonlocal_shift),
        "connected_only": bool(connected_only),
        "disconnected_omitted": disconnected_omitted,
        "n_terms": len(per_pol_terms),
        "terms": per_pol_terms,
        "code": code,
    }
