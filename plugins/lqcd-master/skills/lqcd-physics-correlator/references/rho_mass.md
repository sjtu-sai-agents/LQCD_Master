# Worked Example: Rho Vector Meson Two-Point Correlator ($\rho^+$)

> **Notation**: `prop_l` corresponds to the degenerate light propagator $S_l = S_u = S_d$.

## 1. Interpolating Operator

$$\mathcal{O}_{\rho_i^+} = \bar{d}\,\gamma_i\,u, \qquad i \in \{1, 2, 3\} \; (x, y, z)$$

Dirac adjoint creation operator (using $\gamma_i^\dagger = \gamma_i$, $\{\gamma_4, \gamma_i\} = 0$):

$$\mathcal{O}_{\rho_i^+}^\dagger = \bar{u}\,(\gamma_4 \gamma_i^\dagger \gamma_4)\,d = -\bar{u}\,\gamma_i\,d$$

## 2. Correlator Definition (Polarization-Averaged)

Average over the three spatial vector polarizations for improved statistics:

$$C_\rho(\vec{p}; t, 0) = \frac{1}{3} \sum_{i=1}^{3} \langle \mathcal{O}_{\rho_i^+}(\vec{p}, t)\,\mathcal{O}_{\rho_i^+}^\dagger(\vec{p}, 0) \rangle$$

## 3. Wick Contraction & Simplification

For each spatial polarization $i \in \{1, 2, 3\}$:

$$C_{\rho,i}(\vec{p}; t, 0) = +\sum_{\vec{x},\vec{y}} e^{-i\vec{p}\cdot(\vec{x}-\vec{y})}\,\mathrm{Tr}\!\left[S_d(\vec{y},0;\vec{x},t)\,\gamma_i\,S_u(\vec{x},t;\vec{y},0)\,\gamma_i\right]$$

Apply $\gamma_5$-hermiticity $S_d(\vec{y},0;\vec{x},t) = \gamma_5 S_l^\dagger(\vec{x},t;\vec{y},0)\gamma_5$ and trace cyclicity:

$$C_\rho(\vec{p}; t, 0) = +\frac{1}{3} \sum_{i=1}^{3} \sum_{\vec{x},\vec{y}} e^{-i\vec{p}\cdot(\vec{x}-\vec{y})}\,\mathrm{Tr}\!\left[S_l^\dagger(\vec{x},t;\vec{y},0)\,(\gamma_5 \gamma_i)\,S_l(\vec{x},t;\vec{y},0)\,(\gamma_i \gamma_5)\right]$$

Unlike the pion, $\gamma_5 \gamma_i$ does not cancel to $I_4$ and must be carried explicitly in the spin contraction.

## 4. DeGrand-Rossi Bitmasks (CRITICAL)

In PyQUDA's bitmask encoding:
- $\gamma_x = \gamma_1 \to$ **`gamma.gamma(1)`**
- $\gamma_y = \gamma_2 \to$ **`gamma.gamma(2)`**
- $\gamma_z = \gamma_3 \to$ **`gamma.gamma(4)`** (**NOT** `gamma.gamma(3)`, which is $\gamma_x\gamma_y$!)

```python
G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)
Gx = cp.asarray(gamma.gamma(1), dtype=cp.complex128)
Gy = cp.asarray(gamma.gamma(2), dtype=cp.complex128)
Gz = cp.asarray(gamma.gamma(4), dtype=cp.complex128)
vector_gamma_list = [Gx, Gy, Gz]  # NEVER [gamma(1), gamma(2), gamma(3)]!
```

## 5. Required Propagators & MCP Contraction Codegen

- **1 light propagator** `prop_l` (`m_l` from `get_ensemble_preset`, `tol_l = 1e-10`). (For $J/\psi$, use `prop_c` with `tol_c = 1e-14`; for $D^*/D_s^*$, use `prop_l`/`prop_s` + `prop_c`.)
- Call `mcp__lqcd_tools__generate_meson_2pt` with `gamma_snk="vector"`,
  `gamma_src="vector"` (or explicit list `["gamma_x", "gamma_y", "gamma_z"]`)
  to emit the polarization-averaged `c2_local` loop directly:

```text
mcp__lqcd_tools__generate_meson_2pt(
    antiquark="d",
    quark="u",
    gamma_snk="vector",
    gamma_src="vector",
    nonlocal=False,
    connected_only=True,
)
```

Paste the returned `c2_local` loop verbatim into `main.py`, then gather with
`C_t = core.gatherLattice(c2_local.get(), [0, -1, -1, -1])` outside `useGauge`.
