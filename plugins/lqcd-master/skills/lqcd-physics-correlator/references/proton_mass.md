# Worked Example: Proton Baryon Two-Point Correlator ($p$, $P^+$ Channel)

> **Notation**: `prop_l` corresponds to the degenerate light propagator $S_l = S_u = S_d$.

## 1. Interpolating Operator

$$\mathcal{O}_{p,\gamma} = \epsilon^{abc}\,(u^{T\,a}\,C\gamma_5\,d^b)\,u_\gamma^c$$

Dirac conjugate creation operator ($\bar{\mathcal{O}}_p = \mathcal{O}_p^\dagger \gamma_4$, with $\gamma_4 (C\gamma_5)^\dagger \gamma_4 = -C\gamma_5 = +(C\gamma_5)^T$ in DeGrand-Rossi basis):

$$\bar{\mathcal{O}}_{p,\gamma'} = \epsilon^{a'b'c'}\,\bar{u}_{\gamma'}^{c'}\,(\bar{d}^{b'}\,(C\gamma_5)^T\,\bar{u}^{T\,a'})$$

Since $u$ and $d$ are distinct flavors, the antisymmetric diquark $C\gamma_5$ is non-vanishing.
*(Contrast: for identical-flavor diquarks such as $\Sigma^-(dds)$ or $\Omega_c^0(ssc)$, $C\gamma_5$ vanishes identically by Fermi statistics and MUST be replaced by symmetric $C\gamma_1$ (`Cg1`).)*

## 2. Correlator Definition

Project onto positive parity with $P^+ = \frac{1 + \gamma_4}{2}$:

$$C_p(\vec{p}; t, 0) = \mathrm{Tr}\!\left[P^+ \langle \mathcal{O}_p(\vec{p}, t)\,\bar{\mathcal{O}}_p(\vec{p}, 0) \rangle\right]$$

## 3. Wick Contraction & Simplification

Two Wick topologies contribute (direct and exchange pairing of the two $u$ quarks):

$$
\begin{aligned}
C_p(\vec{p}; t, 0) &= \sum_{\vec{x},\vec{y}} e^{-i\vec{p}\cdot(\vec{x}-\vec{y})}\,\epsilon^{abc}\epsilon^{a'b'c'}\,(C\gamma_5)_{\alpha\beta}\,(C\gamma_5)_{\alpha'\beta'}\,P^+_{\gamma'\gamma} \\
&\quad \times \Big[ S_{u,\alpha\alpha'}^{aa'}(x,y)\,S_{d,\beta\beta'}^{bb'}(x,y)\,S_{u,\gamma\gamma'}^{cc'}(x,y)
  - S_{u,\alpha\gamma'}^{ac'}(x,y)\,S_{d,\beta\beta'}^{bb'}(x,y)\,S_{u,\gamma\alpha'}^{ca'}(x,y) \Big]
\end{aligned}
$$

Applying isospin symmetry $S_u = S_d = S_l$, only a single light propagator `prop_l` is needed.

## 4. Required Propagators

- **1 light propagator** `prop_l` from a point source (or Gaussian-smeared point source if explicitly requested), using `m_l` from `get_ensemble_preset` and `tol_l = 1e-10`.

## 5. MCP Contraction Codegen

Never hand-write baryon Wick contractions — call:

```text
mcp__lqcd_tools__generate_baryon_2pt(
    quark_a="u",
    quark_b="d",
    quark_c="u",
    diquark_gamma="Cg5",
    c_gamma="I4",
    projector="P_plus",
)
```

For symmetric/identical-flavor diquarks (e.g., $\Sigma^-(dds)$ or $\Omega_c^0(ssc)$), pass `diquark_gamma="Cg1"`.
Paste all generated tensor definitions and `c2_local` topologies verbatim into `main.py`, then gather with `C_t = core.gatherLattice(c2_local.get(), [0, -1, -1, -1])` and save `t Re Im` on rank 0.
