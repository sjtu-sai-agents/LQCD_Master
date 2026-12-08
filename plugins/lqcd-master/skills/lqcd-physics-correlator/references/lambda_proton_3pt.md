# Worked Example: $\Lambda \to p$ Baryon Three-Point Correlator (Sequential Source)

> **Notation**: `prop_l` corresponds to $S_l = S_u = S_d$, and `prop_s` corresponds to $S_s$.

## 1. Operators & Current

- **Source baryon** ($\Lambda$ at $t_i = 0$): $\mathcal{O}_\Lambda = \epsilon^{def}\,(u^{T\,d}\,C\gamma_5\,d^e)\,s^f$
- **Sink baryon** ($p$ at $t_f = t_\text{sink}$): $\mathcal{O}_p = \epsilon^{abc}\,(u^{T\,a}\,C\gamma_5\,d^b)\,u^c$
- **Transition current** ($s \to u$ at $\tau$):
  - Vector: $J_V^\mu = \bar{u}\,\gamma_\mu\,s$ (e.g., $\gamma_x =$ `gamma(1)`)
  - Axial: $J_A^\mu = \bar{u}\,\gamma_\mu\gamma_5\,s$ (e.g., $\gamma_x\gamma_5 =$ `Gx @ G5`)
- **Spin/parity projector**: $T_\text{mat} = P^+ = \frac{1 + \gamma_4}{2}$ (or user-specified projector).

## 2. Three-Point Correlator Definition & Momentum-Transfer Sign (Connected Only)

$$C_{3,\Gamma}^\mu(\vec{p}_f, \vec{q}; t_\text{sink}, \tau, 0) = \mathrm{Tr}\!\left[T_\text{mat}\,\langle \mathcal{O}_p(\vec{p}_f, t_\text{sink})\, J_\Gamma^\mu(\vec{q}, \tau)\, \bar{\mathcal{O}}_\Lambda(\vec{p}_i, 0) \rangle\right]$$

**Momentum-transfer Fourier sign consistency**:
For a point source at $\vec{y} = \vec{0}$, intermediate propagation between
$(\vec{0}, 0) \to (\vec{z}, \tau) \to (\vec{x}, t_\text{sink})$ carries spatial
plane-wave phase $e^{+i\vec{p}_f\cdot(\vec{x}-\vec{z})} e^{+i\vec{p}_i\cdot\vec{z}}$.
Projecting the sink onto $\vec{p}_f$ via $e^{-i\vec{p}_f\cdot\vec{x}}$ leaves
$e^{+i(\vec{p}_i - \vec{p}_f)\cdot\vec{z}}$ at the current vertex:
- With **momentum injected by the current** $\vec{q} \equiv \vec{p}_f - \vec{p}_i$,
  the current Fourier factor is **$e^{+i\vec{q}\cdot\vec{z}}$**, because
  $e^{+i\vec{q}\cdot\vec{z}} e^{+i(\vec{p}_i - \vec{p}_f)\cdot\vec{z}} = e^{+i(\vec{q} + \vec{p}_i - \vec{p}_f)\cdot\vec{z}} \implies \delta_{\vec{q},\,\vec{p}_f - \vec{p}_i}$.
- *(Equivalent decay convention: if you define $\vec{q}_\text{decay} \equiv \vec{p}_i - \vec{p}_f$
  as the momentum carried away by the weak current, flip the current Fourier
  factor to **$e^{-i\vec{q}_\text{decay}\cdot\vec{z}}$**! Never mix
  $\vec{q} = \vec{p}_i - \vec{p}_f$ with $e^{+i\vec{q}\cdot\vec{z}}$.)*

Below we use $\vec{q} \equiv \vec{p}_f - \vec{p}_i$ with sink phase
$e^{-i\vec{p}_f\cdot\vec{x}}$ and current phase $e^{+i\vec{q}\cdot\vec{z}}$
($\vec{p}_f = \vec{p}_i = \vec{q} = \vec{0}$ for zero momentum).

## 3. Wick Contraction & Two-Dagger Sequential Source (Including Nonzero-$\vec{q}$ Phase Trace)

The $\bar{u}$ field in $J_\Gamma^\mu = \bar{u}\Gamma_\text{cur} s$ can contract with either of the two $u$ quarks in the proton sink $\mathcal{O}_p$, yielding **two connected topologies** (direct and exchange):

$$
\begin{aligned}
C_{3,\Gamma}^\mu &= \sum_{\vec{x},\vec{z}} e^{-i\vec{p}_f\cdot\vec{x}} e^{+i\vec{q}\cdot\vec{z}}\,\epsilon^{abc}\epsilon^{def}\,(C\gamma_5)_{\alpha\beta}\,(C\gamma_5)_{\alpha_1\beta_1}\,(T_\text{mat})_{\lambda\gamma}\,(\Gamma_\text{cur})_{\rho\sigma} \\
&\quad \times \Big[ S_{u,\alpha\alpha_1}^{ad}(x,0)\,S_{d,\beta\beta_1}^{be}(x,0)\,S_{u,\gamma\rho}^{cr}(x,z)\,S_{s,\sigma\lambda}^{rf}(z,0) \\
&\qquad - S_{u,\alpha\rho}^{ar}(x,z)\,S_{d,\beta\beta_1}^{be}(x,0)\,S_{u,\gamma\alpha_1}^{cd}(x,0)\,S_{s,\sigma\lambda}^{rf}(z,0) \Big]
\end{aligned}
$$

Factor out the active-to-sink line $S_u(x, z)$ by collecting the two spectator propagators ($S_u(x,0)$ and $S_d(x,0)$, both `prop_l`) into the **sink block** $B(x)$ at $t = t_\text{sink}$, then apply the **baryon TWO-dagger sequential-source pipeline** (tracking complex conjugation of $\phi_\text{snk}(\vec{x}) = e^{-i\vec{p}_f\cdot\vec{x}}$ explicitly!):

1. **Sink block $B(\vec{x}, t_\text{sink})$** (carrying $\phi_\text{snk}(\vec{x}) = e^{-i\vec{p}_f\cdot\vec{x}}$):
   Contract the two spectator propagators (`prop_l`, `prop_l`), $\epsilon$, $C\gamma_5$, and $T_\text{mat}$ (emitted directly by `generate_baryon_3pt`; for nonzero $\vec{p}_f$, multiply `B.data` by $e^{-i\vec{p}_f\cdot\vec{x}}$ before Step 2).
2. **First dagger** (conjugates $\phi_\text{snk} \to \phi_\text{snk}^* = e^{+i\vec{p}_f\cdot\vec{x}}$):
   $$B'(x) = \gamma_5\,B^\dagger(x)\,\gamma_5 \;\propto\; e^{+i\vec{p}_f\cdot\vec{x}}\,\gamma_5 B_{\vec{0}}^\dagger(x)\gamma_5$$
   *(Note: `generate_baryon_3pt` absorbs the overall sign convention directly into `B` topologies; hand-written `benchmark/3pt_baryon` places `-` on the first dagger with opposite topology signs — mathematically identical.)*
3. **Sequential source & linear inversion** (using **sink active flavor** `dirac_l`; linear operator preserves $e^{+i\vec{p}_f\cdot\vec{x}}$):
   $$\eta^\text{seq} = \text{sequential12}(B', t_\text{sink}), \qquad S^\text{seq}(z, 0) = D_l^{-1}\eta^\text{seq} = \sum_{\vec{x}} S_u(z, x)\,e^{+i\vec{p}_f\cdot\vec{x}}\,\gamma_5 B_{\vec{0}}^\dagger(x)\gamma_5$$
4. **Second dagger** (conjugates $e^{+i\vec{p}_f\cdot\vec{x}} \to e^{-i\vec{p}_f\cdot\vec{x}}$, restoring the exact sink projection phase!):
   $$S^{\text{seq}\,\dagger}_{\gamma_5}(z, 0) = \gamma_5\,(S^\text{seq}(z, 0))^\dagger\,\gamma_5 = \sum_{\vec{x}} e^{-i\vec{p}_f\cdot\vec{x}}\,B_{\vec{0}}(x)\,\gamma_5 S_u^\dagger(z, x)\gamma_5 = \sum_{\vec{x}} e^{-i\vec{p}_f\cdot\vec{x}}\,B_{\vec{0}}(x)\,S_u(x, z)$$
5. **Final contraction** with the **source active propagator** (`prop_s`) and current phase $e^{+i\vec{q}\cdot\vec{z}}$ (with $\vec{q} = \vec{p}_f - \vec{p}_i$):
   $$C_{3,\Gamma}^\mu(\vec{p}_f, \vec{q}; t_\text{sink}, \tau, 0) = \sum_{\vec{z}} e^{+i\vec{q}\cdot\vec{z}}\,\mathrm{Tr}\!\left[S^{\text{seq}\,\dagger}_{\gamma_5}(z, 0)\,\Gamma_\text{cur}\,S_s(z, 0)\right]$$

> **Nonzero-$\vec{q}$ concrete example**: Suppose $\vec{p}_f = (0,0,1)\frac{2\pi}{L}$ and $\vec{p}_i = \vec{0}$, so $\vec{q} = \vec{p}_f - \vec{p}_i = (0,0,+1)\frac{2\pi}{L}$.
> - Multiply `B.data` by $e^{-i\vec{p}_f\cdot\vec{x}}$ before Dagger 1.
> - Dagger 1 flips it to $e^{+i\vec{p}_f\cdot\vec{x}}$; Dagger 2 restores $e^{-i\vec{p}_f\cdot\vec{x}}$.
> - Multiply the sitewise trace by $e^{+i\vec{q}\cdot\vec{z}}$ before summing over $\vec{z}$ (`-> t`).
> - Total phase multiplying $e^{+i\vec{p}_f\cdot(\vec{x}-\vec{z})} e^{+i\vec{p}_i\cdot\vec{z}}$ is $e^{-i\vec{p}_f\cdot\vec{x}} e^{+i\vec{q}\cdot\vec{z}} e^{+i\vec{p}_f\cdot(\vec{x}-\vec{z})} e^{+i\vec{p}_i\cdot\vec{z}} = e^{+i(\vec{q} + \vec{p}_i - \vec{p}_f)\cdot\vec{z}} = 1$.

> **Propagator role check**:
> - Spectators in `B`: both `prop_l` ($u$ and $d$ run straight from source $\Lambda$ to sink $p$).
> - Sequential inversion flavor: `dirac_l` (the flavor created by $\bar{u}$ in $J = \bar{u}\Gamma_\text{cur} s$, entering the sink $p$).
> - Current-side forward propagator: `prop_s` (the flavor annihilated by $s$ in $J = \bar{u}\Gamma_\text{cur} s$, leaving the source $\Lambda$).

## 4. Required Propagators

- 1 forward light propagator `prop_l` (`m_l`, `tol_l = 1e-10`)
- 1 forward strange propagator `prop_s` (`m_s = -0.2356` on `C24P29` — valence mass, NOT sea `-0.2400`!, `tol_s = 1e-10`)
- 1 light sequential propagator `prop_seq` solved with `dirac_l` from `src_seq` at absolute global sink timeslice `tseq` (`(t_src + t_sep) % latt_size[3]`, NOT local `latt_info.Lt`)

## 5. MCP Contraction Codegen

Call `mcp__lqcd_tools__generate_baryon_3pt` (note `current_antiquark="u"`, `current_quark="s"` for $J = \bar{u}\Gamma_\text{cur} s$):

```text
mcp__lqcd_tools__generate_baryon_3pt(
    src_a="u", src_b="d", src_c="s",
    snk_a="u", snk_b="d", snk_c="u",
    current_antiquark="u",
    current_quark="s",
    gamma_cur="gamma_x",      # or "g1g5" for axial
    projector="P_plus",
    diquark_gamma_snk="Cg5",
    diquark_gamma_src="Cg5",
    tseq=8,                   # absolute global sink timeslice
    connected_only=True,
)
```

Paste the returned complete sink block + two-dagger sequential solve + final
contraction + `C3_t = core.gatherLattice(...)` code verbatim into `main.py`,
and save `C3_t` directly under `if core.getMPIRank() == 0:`.
