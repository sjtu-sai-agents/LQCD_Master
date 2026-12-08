# Worked Example: Pion Two-Point Correlator ($\pi^+$)

> **Notation**: In code, `prop_l` corresponds to the degenerate light propagator $S_l = S_u = S_d$.

## 1. Interpolating Operator

$$\mathcal{O}_{\pi^+} = \bar{d}\,\gamma_5\,u$$

Its Dirac adjoint creation operator is:

$$\mathcal{O}_{\pi^+}^\dagger = \bar{u}\,(\gamma_4 \gamma_5^\dagger \gamma_4)\,d = -\bar{u}\,\gamma_5\,d$$

(using $\gamma_5^\dagger = \gamma_5$, $\{\gamma_4, \gamma_5\} = 0$, $\gamma_4^2 = I_4$).

## 2. Correlator Definition

$$C_\pi(\vec{p}; t, 0) = \langle \mathcal{O}_{\pi^+}(\vec{p}, t)\,\mathcal{O}_{\pi^+}^\dagger(\vec{p}, 0) \rangle = -\sum_{\vec{x},\vec{y}} e^{-i\vec{p}\cdot(\vec{x}-\vec{y})}\,\langle \bar{d}(\vec{x},t)\,\gamma_5\,u(\vec{x},t)\,\bar{u}(\vec{y},0)\,\gamma_5\,d(\vec{y},0) \rangle$$

## 3. Wick Contraction & Simplification

Connected diagram (fermion-loop minus sign cancels the minus sign from $\mathcal{O}_{\pi^+}^\dagger = -\bar{u}\gamma_5 d$):

$$C_\pi(\vec{p}; t, 0) = +\sum_{\vec{x},\vec{y}} e^{-i\vec{p}\cdot(\vec{x}-\vec{y})}\,\mathrm{Tr}\!\left[S_d(\vec{y},0;\vec{x},t)\,\gamma_5\,S_u(\vec{x},t;\vec{y},0)\,\gamma_5\right]$$

Apply $\gamma_5$-hermiticity $S_d(\vec{y},0;\vec{x},t) = \gamma_5 S_d^\dagger(\vec{x},t;\vec{y},0)\gamma_5$, isospin symmetry $S_u = S_d = S_l$, and cyclicity of the trace ($\gamma_5^2 = I_4$):

$$C_\pi(\vec{p}; t, 0) = +\sum_{\vec{x},\vec{y}} e^{-i\vec{p}\cdot(\vec{x}-\vec{y})}\,\mathrm{Tr}\!\left[S_l^\dagger(\vec{x},t;\vec{y},0)\,S_l(\vec{x},t;\vec{y},0)\right]$$

For a point source at $(\vec{x}_0, 0)$ and $\vec{p} = \vec{0}$:

$$C_\pi(\vec{0}; t, 0) \approx +\sum_{\vec{x}} \mathrm{Tr}\!\left[S_{l,\text{pt}}^\dagger(\vec{x}, t)\,S_{l,\text{pt}}(\vec{x}, t)\right] > 0$$

## 4. Required Propagators

- **1 light propagator** `prop_l` (`m_l` from `get_ensemble_preset`, `tol_l = 1e-10`).
- For wall source with momentum $\vec{p} = \vec{p}_1 + \vec{p}_2$, invert two wall propagators with phases $e^{i\vec{p}_1\cdot\vec{y}}$ and $e^{-i\vec{p}_2\cdot\vec{y}}$.

## 5. MCP Contraction Codegen

Never write the contraction by hand — call:

```text
mcp__lqcd_tools__generate_meson_2pt(
    antiquark="d",
    quark="u",
    gamma_snk="gamma5",
    gamma_src="gamma5",
    nonlocal=False,
    connected_only=True,
)
```

Paste the returned `c2_local = contract(...)` code verbatim into `main.py`,
gather with `C_t = core.gatherLattice(c2_local.get(), [0, -1, -1, -1])` outside
any `useGauge` block, and save `t Re Im` on rank 0.
