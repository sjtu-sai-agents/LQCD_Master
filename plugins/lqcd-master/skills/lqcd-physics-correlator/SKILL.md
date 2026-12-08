---
name: lqcd-physics-correlator
description: >
  Lattice QCD hadronic correlator physics reasoning skill. Derives the chain
  from a physics observable to interpolating operators (mesons, baryons,
  nonlocal Wilson-line operators), correlator definitions (2pt, 3pt), Wick
  contractions with gamma5-hermiticity and flavor symmetry, Fermi-statistics
  diquark rules, one-dagger (meson 3pt) vs two-dagger (baryon 3pt) sequential
  source conventions, DeGrand-Rossi gamma bitmasks, and propagator requirements.
  Hands off executable contraction codegen to mcp__lqcd_tools__generate_* and
  spectral fit models to lqcd-physics-spectrum. Trigger on: hadron masses,
  decay constants, form factors, local or nonlocal 2pt correlators, 3pt
  correlators, weak/vector/axial current insertions, sequential sources,
  diquark operators, or Wick contractions. For pure-gauge observables (Wilson
  loops, Polyakov loops, static potential), use pyquda-gauge instead.
---

# LQCD Hadronic Correlator Physics

## Purpose

Derive the physics specification for any hadronic observable:

$$\text{Observable} \;\longrightarrow\; \text{Operator(s)} \;\longrightarrow\; \text{Correlator(s)} \;\longrightarrow\; \text{Wick Contraction} \;\longrightarrow\; \text{Propagator List} \;\longrightarrow\; \text{MCP Codegen}$$

Use `pyquda-tool` and the typed `mcp__lqcd_tools__generate_*` tools to generate
executable contraction code. Never hand-write production einsum strings. For
spectral decomposition and fit templates, hand off to `lqcd-physics-spectrum`.
For pure-gauge observables (Wilson loops, Polyakov loops, topological charge),
use `pyquda-gauge` instead.

---

## Core Physics Conventions (Mandatory)

### 1. Connected-Only Default (CRITICAL)

- **Compute CONNECTED Wick diagrams ONLY by default** for ALL two-point and
  three-point hadronic correlators (including flavor-diagonal 3pt insertions
  like $p \to p$ with $\bar{u}\Gamma u$, $\Lambda \to \Lambda$ with
  $\bar{s}\Gamma s$, and neutral mesons like $\eta_s$, $\eta_c$, $J/\psi$,
  $\phi$).
- **NEVER add stochastic disconnected quark-loop estimators** (e.g., $Z_2$/$Z_4$
  volume noise sources) unless the user **explicitly** asks for disconnected
  diagrams. Adding unrequested stochastic loops injects $O(10^{-5})$ noise that
  destroys $O(10^{-7})$ connected signals and alters the output schema.

### 2. DeGrand-Rossi Euclidean Gamma Basis & PyQUDA Bitmasks

PyQUDA uses the Hermitian DeGrand-Rossi Euclidean Dirac basis ($\gamma_\mu^\dagger = \gamma_\mu$ for $\mu = 1,2,3,4,5$, $\{\gamma_\mu, \gamma_\nu\} = 2\delta_{\mu\nu}$):

$$
\gamma_1 = \begin{pmatrix} 0 & i\sigma_1 \\ -i\sigma_1 & 0 \end{pmatrix},\quad
\gamma_2 = \begin{pmatrix} 0 & -i\sigma_2 \\ i\sigma_2 & 0 \end{pmatrix},\quad
\gamma_3 = \begin{pmatrix} 0 & i\sigma_3 \\ -i\sigma_3 & 0 \end{pmatrix},\quad
\gamma_4 = \begin{pmatrix} 0 & I_2 \\ I_2 & 0 \end{pmatrix},\quad
\gamma_5 = \gamma_1\gamma_2\gamma_3\gamma_4 = \begin{pmatrix} I_2 & 0 \\ 0 & -I_2 \end{pmatrix}
$$

Charge conjugation matrix: $C = \gamma_2 \gamma_4$ ($C^T = -C$, $C^\dagger = -C$, $\gamma_4 C^\dagger \gamma_4 = +C$).
Transpose signs: $\gamma_1^T = -\gamma_1$, $\gamma_2^T = +\gamma_2$, $\gamma_3^T = -\gamma_3$, $\gamma_4^T = +\gamma_4$, $\gamma_5^T = +\gamma_5$.

**PyQUDA 4-bit encoding** (`bit0=x`, `bit1=y`, `bit2=z`, `bit3=t`, ordered $\gamma_1^{b_0}\gamma_2^{b_1}\gamma_3^{b_2}\gamma_4^{b_3}$):

| PyQUDA Call | Binary | Matrix | Notes |
|---|---|---|---|
| `gamma.gamma(0)` | `0000` | $I_4$ (`gamma_0`) | Identity |
| `gamma.gamma(1)` | `0001` | $\gamma_1 = \gamma_x$ | Spatial $x$ |
| `gamma.gamma(2)` | `0010` | $\gamma_2 = \gamma_y$ | Spatial $y$ |
| `gamma.gamma(3)` | `0011` | $\gamma_1\gamma_2$ | **TRAP: $\gamma_1\gamma_2 \neq \gamma_z$!** |
| `gamma.gamma(4)` | `0100` | $\gamma_3 = \gamma_z$ | Spatial $z$ |
| `gamma.gamma(8)` | `1000` | $\gamma_4 = \gamma_t$ | Temporal $t$ |
| `gamma.gamma(15)` | `1111` | $\gamma_5 = \gamma_1\gamma_2\gamma_3\gamma_4$ | Pseudoscalar |

> **CRITICAL WARNING**: `gamma.gamma(3)` is $\gamma_x \gamma_y$, **NOT** $\gamma_z$!
> Spatial vector polarizations are ALWAYS `[gamma.gamma(1), gamma.gamma(2), gamma.gamma(4)]`.

**Composite matrices** (prefer explicit matrix products in code to avoid bitmask sign flips):
- $C = \gamma_2\gamma_4$ = `gamma.gamma(2) @ gamma.gamma(8)` (= `gamma.gamma(10)`)
- $C\gamma_5$ = `Cmat @ G5` (= `gamma.gamma(5)`)
- $C\gamma_1$ = `Cmat @ Gx` (= `gamma.gamma(11)`)
- $\gamma_1\gamma_5$ = `Gx @ G5` (= `+gamma.gamma(14)`)
- $\gamma_2\gamma_5$ = `Gy @ G5` (= `-gamma.gamma(13)` — sign flip!)
- $\gamma_3\gamma_5$ = `Gz @ G5` (= `+gamma.gamma(11)`)
- $\gamma_4\gamma_5$ = `Gt @ G5` (= `-gamma.gamma(7)` — sign flip!)

### 3. Fermi-Statistics Diquark Rule for Baryons (CRITICAL)

A standard baryon interpolating operator has the color-singlet diquark–quark form:

$$\mathcal{O}_B = \epsilon^{abc}\,(q_a^{T\,a}\,\Gamma_\text{dq}\,q_b^b)\,(\Gamma_c\,q_c^c)$$

Because $\epsilon^{abc}$ is antisymmetric in $(a,b)$ and Grassmann quark fields
anticommute, swapping the two diquark fields gives:

$$\epsilon^{abc}\,(q_a^{T\,a}\,\Gamma_\text{dq}\,q_b^b) = +\epsilon^{abc}\,(q_b^{T\,a}\,\Gamma_\text{dq}^T\,q_a^b)$$

Therefore:
- **Antisymmetric diquark** $\Gamma_\text{dq} = C\gamma_5$ satisfies $(C\gamma_5)^T = -C\gamma_5$:
  - Valid when $q_a \neq q_b$ (e.g., $p = (ud)u$, $\Lambda = (ud)s$, $\Xi^- = (ds)s$, $\Lambda_c = (ud)c$, $\Xi_c = (us)c$, $\Xi_{cc} = (dc)c$, $\Omega_{cc} = (sc)c$).
  - **VANISHES IDENTICALLY ($\equiv 0$) when $q_a = q_b$** ($uu, dd, ss, cc$)!
- **Symmetric diquark** $\Gamma_\text{dq} = C\gamma_\mu$ ($\mu = 1,2,3,4$) satisfies $(C\gamma_\mu)^T = +C\gamma_\mu$:
  - **REQUIRED** whenever the diquark has identical flavors ($uu, dd, ss, cc$, e.g., $\Sigma^+ = (uu)s$, $\Sigma^- = (dd)s$, $\Omega_c^0 = (ss)c$, or symmetric $(cc)q$) or when a flavor-symmetric diquark is explicitly requested (e.g., $\Sigma_c^+ = (ud)c$ with $C\gamma_1$).
  - Standard single-component choice: `diquark_gamma="Cg1"` ($C\gamma_1 = C\gamma_x$). Do **not** average over $\gamma_x,\gamma_y,\gamma_z$ unless explicitly requested.
- **`C @ Gx, C @ Gx` vs. `C @ Gx, Gx @ C` conventions**:
  - In the DeGrand-Rossi basis, $C\gamma_1 = +\gamma_1 C$ (they commute!), so `C @ Gx` and `Gx @ C` are identical matrices (`C @ Gz == +Gz @ C` as well, whereas `C @ Gy == -Gy @ C` and `C @ Gt == -Gt @ C`).
  - Pass `diquark_gamma="Cg1"` (and optional `diquark_gamma_src` if an asymmetric source/sink gamma is explicitly required) to `mcp__lqcd_tools__generate_baryon_2pt`.
  - Note that `generate_baryon_2pt` automatically catches identical-flavor `Cg5` diquarks (`quark_a == quark_b` with `Cg5`) and returns an error recommending `Cg1`.

### 4. Meson 3pt (ONE Dagger: Two Topologies) vs. Baryon 3pt (TWO Daggers) (CRITICAL)

For sequential-source three-point correlators
$C_3(\tau, t_\text{sink}) = \langle \mathcal{O}_\text{snk}(t_\text{sink})\, J(\tau)\, \mathcal{O}_\text{src}^\dagger(0) \rangle$
with current $J = \bar{q}_f \Gamma_\text{cur} q_i$ and source effective matrix
$\Gamma_{\text{src,eff}} \equiv -\Gamma_\text{src}^D = -\gamma_4 \Gamma_\text{src}^\dagger \gamma_4$
(which equals $+\Gamma_\text{src}$ for $\gamma_5, \gamma_i, \gamma_i\gamma_5$,
and $-\Gamma_\text{src}$ for $I_4, \gamma_4, \gamma_4\gamma_5$):

| Stage | **Meson 3pt — Antiquark Spectator** (`generate_meson_3pt`, e.g. $D^0 \to K^-$, $B^- \to D^0$) — **ONE Dagger** | **Meson 3pt — Quark Spectator** (`generate_meson_3pt`, e.g. $\bar{b}\gamma_5 u \to \bar{c}\gamma_5 u$ via $\bar{b}\Gamma c$) — **ONE Dagger** | **Baryon 3pt** (`generate_baryon_3pt`, e.g. $\Lambda \to p$, $\Lambda_b \to \Lambda_c$) — **TWO Daggers** |
|---|---|---|---|
| **Sink block `B`** | `B = Gamma_snk_bar @ S_spec @ Gamma_src_bar`, where $\bar{\Gamma}_\text{snk} = \gamma_5 \Gamma_\text{snk}^\dagger \gamma_5$ and $\bar{\Gamma}_\text{src} = \gamma_5 \Gamma_{\text{src,eff}}^\dagger \gamma_5$ (**NO dagger on `B`**) | `B = Gamma_snk @ S_spec @ Gamma_src_eff` (**NO dagger on `B`**) | `B` contracted from 2 forward spectator propagators, $\epsilon$, $\Gamma_\text{dq}$, $T_\text{mat}$ |
| **Dagger on `B` (before `sequential12`)** | **NONE — DO NOT dagger `B`!** | **NONE — DO NOT dagger `B`!** | **YES (1st dagger)**: `B = G5 @ B.conj().T @ G5` (overall convention sign absorbed into `B` topologies by `generate_baryon_3pt`) |
| **Sequential source & solve** | `src_seq = source.sequential12(B, t_sink)` $\to$ invert `dirac_{seq}` $\to$ `prop_seq` | `src_seq = source.sequential12(B, t_sink)` $\to$ invert `dirac_{seq}` $\to$ `prop_seq` | `src_seq = source.sequential12(B, t_sink)` $\to$ invert `dirac_{seq}` $\to$ `prop_seq` |
| **Single / 2nd $\gamma_5$-dagger** | **On `prop_seq`**: `prop_seq_dag = G5 @ prop_seq.conj().T @ G5` (`S_fwd` stays forward) | **On forward antiquark `S_fwd`**: `prop_fwd_dag = G5 @ S_fwd.conj().T @ G5` (**`prop_seq` stays forward!**) | **On `prop_seq` (2nd dagger)**: `prop_seq_dag = G5 @ prop_seq.conj().T @ G5` |
| **Final contraction** | $\mathrm{Tr}[\text{prop\_seq\_dag} \cdot \Gamma_\text{cur} \cdot S_\text{fwd}]$ | $\mathrm{Tr}[\text{prop\_seq} \cdot \text{prop\_fwd\_dag} \cdot \Gamma_\text{cur}]$ | $\mathrm{Tr}[\text{prop\_seq\_dag} \cdot \Gamma_\text{cur} \cdot S_\text{fwd}]$ |

> **Why the topologies differ**:
> - In **antiquark-spectator meson 3pt**, the spectator antiquark runs backward
>   ($t_\text{sink} \to 0$) and its $\gamma_5$-hermiticity already puts `B` into
>   forward index order for `sequential12`; only `prop_seq` is $\gamma_5$-daggered
>   to reverse the active line from $t_\text{sink}$ back to $\tau$.
> - In **quark-spectator meson 3pt**, the spectator quark runs forward
>   ($0 \to t_\text{sink}$) and the sequential line already runs $t_\text{sink} \to \tau$
>   (no dagger on `B` or `prop_seq`), while the forward antiquark line $0 \to \tau$
>   gets the single $\gamma_5$-dagger (`prop_fwd_dag`) and the trace order is
>   $\mathrm{Tr}[\text{prop\_seq} \cdot \text{prop\_fwd\_dag} \cdot \Gamma_\text{cur}]$.
> - In **baryon 3pt**, both spectator quarks run forward ($0 \to t_\text{sink}$),
>   requiring TWO daggers: once on `B` before `sequential12` and once on
>   `prop_seq` after inversion.
>
> **Always use `mcp__lqcd_tools__generate_meson_3pt` and
> `mcp__lqcd_tools__generate_baryon_3pt`** so the exact topology, dagger target,
> $-\Gamma_\text{src}^D$ factor, index order, and sign are guaranteed automatically.
> Note: `tseq` passed to `source.sequential12(B, tseq)` is the **absolute global
> sink timeslice** (`(t_src + t_sep) % latt_size[3]`, using global `latt_size[3]`
> rather than local `latt_info.Lt`; equals `t_sep` when `t_src = 0`).

---

## Step-by-Step Derivation Workflow

### Step 1: Write Interpolating Operators & Current
- **Meson**: $\mathcal{O}_M = \bar{q}_1 \Gamma q_2$, Dirac conjugate $\mathcal{O}_M^\dagger = \bar{q}_2 \Gamma^D q_1$ with $\Gamma^D \equiv \gamma_4 \Gamma^\dagger \gamma_4$.
  - Pseudoscalar ($\pi, K, \eta_s, \eta_c, D, D_s, B, B_s, B_c$): $\Gamma = \gamma_5$ (`gamma(15)`), $\Gamma^D = -\gamma_5$.
  - Vector ($\rho, K^*, \phi, J/\psi, D^*, D_s^*$): $\Gamma = \gamma_i$ ($i \in \{x,y,z\} \leftrightarrow$ `gamma(1), gamma(2), gamma(4)`), $\Gamma^D = -\gamma_i$. Average over the 3 spatial polarizations for 2pt when requested; single polarization $\gamma_x$ (`gamma(1)`) when specified in 3pt.
  - Nonlocal (quasi-DA / PDF): $\mathcal{O}_M(x;z) = \bar{q}_1(x)\,\Gamma\,W(x, x+z\hat{n})\,q_2(x+z\hat{n})$, applying the Wilson-line shift `covDev` on the **quark** propagator $q_2$ using **unsmeared** gauge links (unless otherwise specified).
- **Baryon**: $\mathcal{O}_B = \epsilon^{abc}(q_a^{T\,a} \Gamma_\text{dq} q_b^b)(\Gamma_c q_c^c)$, parity projector $P^+ = (I + \gamma_4)/2$ (`P_plus`) or $P^- = (I - \gamma_4)/2$ (`P_minus`).
- **3pt current**: $J_\Gamma = \bar{q}_f \Gamma_\text{cur} q_i$ for transition $q_i \to q_f$.
  - Vector: $\Gamma_\text{cur} = \gamma_\mu$ (e.g., $\gamma_x =$ `gamma(1)`).
  - Axial: $\Gamma_\text{cur} = \gamma_\mu \gamma_5$ (e.g., $\gamma_x\gamma_5 =$ `Gx @ G5`).
  - MCP argument mapping: `current_antiquark = q_f` (barred/final flavor), `current_quark = q_i` (unbarred/initial flavor).

### Step 2: Wick Contraction, $\gamma_5$-Hermiticity & Flavor Symmetry
- Contract quark-antiquark pairs into propagators $S_f(x, y)$.
- Apply $\gamma_5$-hermiticity $S_f(y, x) = \gamma_5 S_f^\dagger(x, y) \gamma_5$ to express backward lines in terms of forward propagators.
- Exploit isospin symmetry ($S_u = S_d \equiv S_l$, coded as `prop_l`) to minimize inversions.
- **General connected meson 2pt Wick formula** (fermion-loop minus sign explicit):
  $$C_M^\text{conn}(x, y) = \langle \mathcal{O}_\text{snk}(x)\,\mathcal{O}_\text{src}^\dagger(y) \rangle_\text{conn} = -\mathrm{Tr}\!\left[S_{q_1}^\dagger(x, y)\,(\gamma_5 \Gamma_\text{snk})\,S_{q_2}(x, y)\,(\Gamma_\text{src}^D \gamma_5)\right] = +\mathrm{Tr}\!\left[S_{q_1}^\dagger(x, y)\,(\gamma_5 \Gamma_\text{snk})\,S_{q_2}(x, y)\,(-\Gamma_\text{src}^D \gamma_5)\right]$$
  Check: for $\Gamma_\text{snk} = \Gamma_\text{src} = \gamma_5$, $\Gamma_\text{src}^D = -\gamma_5 \implies -\Gamma_\text{src}^D\gamma_5 = +I_4$, yielding $+\mathrm{Tr}[S_{q_1}^\dagger S_{q_2}]$ (which is a strictly non-negative squared Frobenius norm $\mathrm{Tr}[S^\dagger S] = \|S\|_F^2 \ge 0$ configuration-by-configuration for **degenerate propagators** $S_{q_1} = S_{q_2}$, e.g. $\pi, \eta_s, \eta_c$; for non-degenerate channels like $K$ or $D$, the formula has the same `+` sign and positive ensemble average, though individual configurations need not be a squared norm). For $\Gamma_\text{snk} = \Gamma_\text{src} = \gamma_i$, $\Gamma_\text{src}^D = -\gamma_i \implies -\Gamma_\text{src}^D\gamma_5 = +\gamma_i\gamma_5$, yielding $+\mathrm{Tr}[S_{q_1}^\dagger (\gamma_5\gamma_i) S_{q_2} (\gamma_i\gamma_5)]$.

### Step 3: Propagator Requirements & Source Strategy
List required flavors, masses (from `get_ensemble_preset`), source type, smearing, and momenta:
- **Point source** at $[x_0, y_0, z_0, t_0]$: all flavors from one point; momentum phase is a global constant and can be dropped at source (`phase = 1`), keeping $e^{-i\vec{p}\cdot\vec{x}}$ at sink.
- **Wall source** at $t_0$: requires momentum splitting $\vec{p} = \vec{p}_1 + \vec{p}_2$ (equal split, e.g., $p_z=2 \to (0,0,1)+(0,0,1)$) with phases $e^{+i\vec{p}_1\cdot\vec{y}}$ and $e^{-i\vec{p}_2\cdot\vec{y}}$; suitable for mesons, not standard for 3-quark baryons.
- **Smeared source** (Gaussian/Wuppertal): apply **ONLY** when requested by the user. Never add unrequested Gaussian smearing to a point-source specification.
- **Autonomous vs. interactive rule**: If the user prompt specifies source type, position, smearing, and $t_\text{sink}$, proceed directly to codegen without pausing to ask. Only ask if essential source/ensemble choices are missing.

### Step 4: Handoff to Deterministic MCP Codegen
Call the matching `mcp__lqcd_tools__generate_*` tool (see the `lqcd-workflow` skill for full parameter schemas):
- Meson 2pt (local or nonlocal) $\to$ `mcp__lqcd_tools__generate_meson_2pt`
- Baryon 2pt $\to$ `mcp__lqcd_tools__generate_baryon_2pt`
- Meson 3pt $\to$ `mcp__lqcd_tools__generate_meson_3pt`
- Baryon 3pt $\to$ `mcp__lqcd_tools__generate_baryon_3pt`
- Multi-hadron 2pt $\to$ `mcp__lqcd_tools__generate_multi_hadron_2pt`

---

## Worked Examples (`references/`)

- `references/pion_mass.md` — $\pi^+$ local 2pt derivation & `generate_meson_2pt` call
- `references/rho_mass.md` — $\rho^+$ vector 2pt polarization averaging (`gamma(1), gamma(2), gamma(4)`)
- `references/proton_mass.md` — Proton positive-parity 2pt derivation & `generate_baryon_2pt` call
- `references/lambda_proton_3pt.md` — $\Lambda \to p$ baryon 3pt two-dagger sequential source & `generate_baryon_3pt` call

---

## Common Pitfalls

1. **Adding unrequested disconnected loops**: Flavor-diagonal 2pt/3pt channels default to **connected-only** unless the user explicitly asks for disconnected diagrams.
2. **Bitmask bug `gamma(3)` for $\gamma_z$**: `gamma(3)` is $\gamma_x\gamma_y$; $\gamma_z$ is **`gamma(4)`**.
3. **Using `Cg5` on identical-flavor diquarks**: $(q^T C\gamma_5 q)$ vanishes identically for $uu, dd, ss, cc$; use `Cg1` ($C\gamma_x$).
4. **Wrong dagger count or topology in 3pt**: Meson 3pt ALWAYS has **ONE** dagger (NEVER dagger `B`; dagger `prop_seq` for antiquark-spectator, OR dagger `prop_fwd` for quark-spectator with reversed trace order). Baryon 3pt has **TWO** daggers (`B` before `sequential12`, then `prop_seq` after inversion). Always use `generate_meson_3pt` / `generate_baryon_3pt`.
5. **Reversing `current_antiquark` and `current_quark`**: For $q_i \to q_f$ via $J = \bar{q}_f \Gamma q_i$, set `current_antiquark = q_f` and `current_quark = q_i`.
6. **Periodic vs. anti-periodic composite BC**: Mesons have periodic BC ($(-1)^2 = +1$, cosh); baryons have anti-periodic BC ($(-1)^3 = -1$, opposite-parity backward state). See `lqcd-physics-spectrum`.
