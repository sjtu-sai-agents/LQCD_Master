---
name: lqcd-physics-spectrum
description: >
  Lattice QCD spectral decomposition skill. Starting from a two-point or
  three-point correlator definition, derives its Euclidean-time spectral
  expansion: completeness relation, overlap factors, finite-T periodic
  (meson cosh) vs anti-periodic opposite-parity (baryon) backward-state
  structure, 3pt overlap-matrix-element factorization, thermal wrap-around
  effects, and fit function templates for lqcd-analysis. Trigger on: spectral
  decomposition, excited-state contamination, two-point or three-point fit
  models, backward-propagating states, parity partners, or "what fit function
  should I use?".
---

# LQCD Spectral Decomposition & Fit Templates

## Purpose

Map a correlator definition to its exact Euclidean-time spectral expansion and
fit model template:

$$\text{Correlator(s)} \;\longrightarrow\; \text{Spectral Expansion} \;\longrightarrow\; \text{Fit Function Template (`lqcd-analysis`)}$$

Use `lqcd-physics-correlator` first if operators and correlator definitions are
not yet established. Hand the resulting fit templates directly to
`lqcd-analysis`.

---

## 1. Completeness Relation & Overlap Factors

An interpolating operator $\mathcal{O}$ carrying quantum numbers $J^{PC}$
couples to every Hamiltonian eigenstate $|n, \vec{p}\rangle$ (ordered by energy
$E_0 < E_1 < E_2 < \dots$) in that symmetry sector:

$$\langle 0 | \mathcal{O} | n, \vec{p} \rangle = Z_n(\vec{p})$$

With relativistic state normalization
$\langle n, \vec{p} | m, \vec{q} \rangle = 2 E_n(\vec{p}) V\,\delta_{\vec{p}\vec{q}}\delta_{nm}$
on spatial volume $V = L^3$:

$$\mathbf{1} = |0\rangle\langle 0| + \sum_{n \ge 0}\sum_{\vec{p}} \frac{1}{2 E_n(\vec{p})\,V}\,|n, \vec{p}\rangle\langle n, \vec{p}|$$

---

## 2. Two-Point Correlator Spectral Decomposition

For $C_2(\vec{p}; t) = \langle \mathcal{O}(\vec{p}, t)\,\mathcal{O}^\dagger(\vec{p}, 0)\rangle$
at infinite temporal extent ($T \to \infty$):

$$C_2(\vec{p}; t) = \sum_{n \ge 0} A_n(\vec{p})\,e^{-E_n(\vec{p})\,t}, \qquad \tilde{Z}_n(\vec{p}) \equiv \frac{Z_n(\vec{p})}{\sqrt{2 E_n(\vec{p})}}, \qquad A_n(\vec{p}) \equiv |\tilde{Z}_n(\vec{p})|^2 = \frac{|Z_n(\vec{p})|^2}{2 E_n(\vec{p})} > 0$$

(Volume and source/sink normalization conventions are absorbed into $Z_n$.)

### Finite Temporal Extent $T$: Composite Boundary Conditions

Quark fields satisfy anti-periodic temporal boundary conditions
($q(\vec{x}, t + T) = -q(\vec{x}, t)$), so a composite $N_q$-quark hadron picks
up phase $(-1)^{N_q}$ around the temporal circle:

1. **Mesons ($N_q = 2$, effective periodic BC, $(-1)^2 = +1$)**:
   Forward and backward states are identical in mass, with time-reflection
   parity $\eta_T \in \{+1, -1\}$:
   $$C_2^\text{meson}(t) = \sum_{n \ge 0} A_n \left(e^{-E_n t} + \eta_T\,e^{-E_n (T - t)}\right)$$
   - **Time-reflection-even channels ($\eta_T = +1$, $\cosh$-like)**: applies to
     identical source/sink operators ($\mathcal{O}_\text{snk} = \mathcal{O}_\text{src}$).
     Fold with `+`: $C_\text{fold}(t) = \frac{1}{2}[C(t) + C((-t)\bmod T)]$, and
     use the $\cosh$ effective mass.
   - **Time-reflection-odd channels ($\eta_T = -1$, $\sinh$-like)**: occurs for
     mixed operators with opposite time-reversal parity (e.g., $\langle A_4(t) P^\dagger(0)\rangle$).
     **NEVER fold with a `+` sign** (that cancels the channel identically to
     zero!) — either fold with $\eta_T = -1$,
     $C_\text{fold}(t) = \frac{1}{2}[C(t) - C((-t)\bmod T)]$, or fit unfolded
     with $e^{-E_n t} - e^{-E_n (T - t)}$.

2. **Baryons ($N_q = 3$, effective anti-periodic BC, $(-1)^3 = -1$)**:
   With parity projector $P^\pm = \frac{1 \pm \gamma_4}{2}$, the backward
   propagating state has **opposite parity** to the forward state:
   $$C_2^{P^+}(t) = \sum_{n \ge 0} A_n^+ e^{-E_n^+ t} - \sum_{n \ge 0} A_n^- e^{-E_n^- (T - t)}$$
   $$C_2^{P^-}(t) = \sum_{n \ge 0} A_n^- e^{-E_n^- t} - \sum_{n \ge 0} A_n^+ e^{-E_n^+ (T - t)}$$
   - **Do NOT fold** $C_2^{P^+}(t)$ with $C_2^{P^+}(T-t)$ — they are **different
     physical states** (e.g., $N(939)$ positive parity vs. $N^*(1535)$ negative
     parity)! Either fit forward-only at $t \ll T/2$, fit the full two-parity
     model above, or average $C_2^{P^+}(t)$ with $-C_2^{P^-}(T-t)$ if both
     projectors were measured.

### Excited-State Contamination Scaling

Expanding the **discrete log effective mass** $m_\text{eff}^\text{log}(t) = \log[C(t)/C(t+1)]$
at large $t$ (with spectral gaps $\Delta E_n = E_n - E_0 > 0$):

$$m_\text{eff}^\text{log}(t) = E_0 + \frac{A_1}{A_0}\left(1 - e^{-\Delta E_1}\right) e^{-\Delta E_1\,t} + O\!\left(e^{-\min(2\Delta E_1,\,\Delta E_2)\,t}\right)$$

*(Under a two-state truncation — or whenever $\Delta E_2 \ge 2\Delta E_1$ — the
remainder is $O(e^{-2\Delta E_1\,t})$; if a third state lies closer,
$e^{-\Delta E_2 t}$ precedes $e^{-2\Delta E_1 t}$. In the small-gap /
continuum-derivative limit $-\partial_t \log C(t)$, $1 - e^{-\Delta E_1} \approx \Delta E_1$,
whereas on a finite discrete lattice the exact leading coefficient is
$1 - e^{-\Delta E_1}$.)* Smeared sources increase $|Z_0| / |Z_{n \ge 1}|$,
shrinking $A_1 / A_0$ and producing an earlier plateau.

---

## 3. Three-Point Correlator Spectral Decomposition & Relativistic Normalization

For $C_3(\tau, t_\text{sep}) = \langle \mathcal{O}_f(\vec{p}_f, t_\text{sep})\,J(\vec{q}, \tau)\,\mathcal{O}_i^\dagger(\vec{p}_i, 0)\rangle$
with $0 < \tau < t_\text{sep}$ and $t_\text{sep} \ll T$:

Insert completeness on both sides of the current $J$:

$$C_3(\tau, t_\text{sep}) = \sum_{n, m \ge 0} \frac{Z_n^f\,(Z_m^i)^*}{4\,E_n^f\,E_m^i}\,\langle n, \vec{p}_f | J | m, \vec{p}_i \rangle\,e^{-E_n^f (t_\text{sep} - \tau)}\,e^{-E_m^i \tau}$$

Rewriting in terms of the **lattice-normalized overlaps**
$\tilde{Z}_n \equiv Z_n / \sqrt{2 E_n}$ (so $C_2(t) = \sum_n |\tilde{Z}_n|^2 e^{-E_n t} + \dots$)
and the **reduced matrix element**:

$$\widetilde{\mathcal{M}}_{nm} \equiv \frac{\langle n, \vec{p}_f | J | m, \vec{p}_i \rangle}{2\sqrt{E_n^f\,E_m^i}} \qquad \Longleftrightarrow \qquad \mathcal{M}_{nm} \equiv \langle n, \vec{p}_f | J | m, \vec{p}_i \rangle = 2\sqrt{E_n^f\,E_m^i}\,\widetilde{\mathcal{M}}_{nm}$$

gives the exact factorized form used by ratio, summation, and simultaneous fits:

$$C_3(\tau, t_\text{sep}) = \sum_{n, m \ge 0} \tilde{Z}_n^f\,\widetilde{\mathcal{M}}_{nm}\,(\tilde{Z}_m^i)^*\,e^{-E_n^f (t_\text{sep} - \tau)}\,e^{-E_m^i \tau}$$

### Key Factorization for Simultaneous $C_2 + C_3$ Fits

- $C_2^i$ and $C_2^f$ determine $E_m^i, |\tilde{Z}_m^i|$ and $E_n^f, |\tilde{Z}_n^f|$.
- The plateau ratio $R(\tau, t_\text{sep})$, summation slope, and simultaneous
  fit parameter `M00` all extract the **reduced matrix element**
  $\widetilde{\mathcal{M}}_{00} = \langle 0, \vec{p}_f | J | 0, \vec{p}_i \rangle / (2\sqrt{E_0^f E_0^i})$
  (up to overlap phases, $+1$ for elastic channels or real positive overlaps).
- Multiply by **$2\sqrt{E_0^f E_0^i}$** (or $2 E_0$ for elastic $f=i$) to obtain
  the relativistically normalized matrix element $\mathcal{M}_{00} = \langle 0, \vec{p}_f | J | 0, \vec{p}_i \rangle$.
- For transition processes ($f \neq i$, e.g., $D \to K$, $B \to D$, $\Lambda_b \to \Lambda_c$, $\Lambda \to p$), initial and final states have **distinct** spectra $\{E_m^i, \tilde{Z}_m^i\}$ and $\{E_n^f, \tilde{Z}_n^f\}$.

### Thermal Wrap-Around Effects

When $t_\text{sep}$ is not small relative to $T$ (especially for light mesons
like $\pi$), thermal terms proportional to $e^{-E_0 (T - t_\text{sep})}$ can
enter $C_3$ and must be included in the fit model if $m_\pi (T - t_\text{sep})$
is small.

---

## 4. Fit Template Summary (`lqcd-analysis` Handoff)

Parametrize state energies via strictly positive gaps
$E_0 = \Delta E_0$, $E_n = E_{n-1} + \Delta E_n$ ($\Delta E_k > 0$ enforced via
`log(dEk)` priors in `lsqfit`) to prevent state swapping.

| Correlator | Fit Model Template | Free Parameters | Folding |
|---|---|---|---|
| $C_2^\text{meson}(t)$ | $\sum_{n=0}^{N-1} A_n\left(e^{-E_n t} + \eta_T\,e^{-E_n(T-t)}\right)$ | $\{\Delta E_n, A_n\}$ | Yes with sign $\eta_T \in \{+1,-1\}$ (or leave unfolded) |
| $C_2^{P^+\text{baryon}}(t)$ | $\sum_{n} A_n^+ e^{-E_n^+ t} - \sum_{m} A_m^- e^{-E_m^-(T-t)}$ | $\{\Delta E_n^+, A_n^+, \Delta E_m^-, A_m^-\}$ | **No** (opposite parity) |
| $C_3(\tau, t_\text{sep})$ (elastic) | $\sum_{n,m} \tilde{Z}_n \widetilde{\mathcal{M}}_{nm} \tilde{Z}_m\,e^{-E_n(t_\text{sep}-\tau)} e^{-E_m \tau}$ | $\{\Delta E_n, \tilde{Z}_n, \widetilde{\mathcal{M}}_{nm}\}$ (joint with $C_2$); $\mathcal{M}_{00} = 2E_0\widetilde{\mathcal{M}}_{00}$ | **No** |
| $C_3(\tau, t_\text{sep})$ (transition $i \to f$) | $\sum_{n,m} \tilde{Z}_n^f \widetilde{\mathcal{M}}_{nm} \tilde{Z}_m^i\,e^{-E_n^f(t_\text{sep}-\tau)} e^{-E_m^i \tau}$ | $\{\Delta E_m^i, \tilde{Z}_m^i, \Delta E_n^f, \tilde{Z}_n^f, \widetilde{\mathcal{M}}_{nm}\}$ (joint with $C_2^i, C_2^f$); $\mathcal{M}_{00} = 2\sqrt{E_0^f E_0^i}\widetilde{\mathcal{M}}_{00}$ | **No** |

---

## Common Pitfalls

1. **Folding a baryon correlator**: $C_2^{P^+}(T - t)$ is the **opposite-parity** state with a minus sign, never the same state as $C_2^{P^+}(t)$.
2. **Using single-channel $E_n, Z_n$ for a transition 3pt**: $B \to D$ or $\Lambda \to p$ requires separate initial and final spectra $\{E^i, Z^i\}$ and $\{E^f, Z^f\}$ (or the general asymmetric ratio formula in `lqcd-analysis`).
3. **Unordered excited-state energies**: Always use `log(dE_k)` positive-gap priors in `lsqfit` so $E_0 < E_1 < \dots$ is guaranteed.
