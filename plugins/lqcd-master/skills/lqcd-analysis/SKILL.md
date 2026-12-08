---
name: lqcd-analysis
description: >
  Lattice QCD statistical analysis and fitting skill. Takes pre-computed
  multi-configuration correlator data from disk and extracts hadron masses,
  amplitudes, matrix elements, form factors, and dispersion relations with
  controlled statistical and systematic errors. Covers source-time shifting,
  correlator folding, jackknife/bootstrap resampling, gvar/lsqfit correlated
  multi-state fits, effective mass, 3pt ratio/summation/simultaneous C2+C3
  fits, SVD cuts, fit diagnostics (chi2/dof, Q, AIC, prior-posterior shrink),
  and conversion to physical units. Uses fit templates from
  lqcd-physics-spectrum. Trigger on: analyze correlators, fit data, extract
  mass, effective mass, matrix element, dispersion relation, speed of light,
  jackknife, resampling, or lsqfit.
---

# LQCD Correlator Analysis Pipeline

## Purpose

Extract physics results (masses, overlaps, matrix elements, form factors,
dispersion relations) from **pre-computed per-configuration correlator data**
already on disk ($N_\text{cfg}$ configurations).

- **Analysis script only**: Never load gauge configurations or compute quark
  propagators in an analysis script (data production belongs in `pyquda-tool`
  or `pyquda-gauge`).
- **Ensemble-averaged quantities only**: Single-configuration correlators carry
  no physical statistical error; always resample over $N_\text{cfg}$ gauge
  configurations.

---

## Code Style

- **Flat, self-contained top-to-bottom script**: Hardcode file paths, fit
  ranges (`t_min`, `t_max`), `n_states`, lattice extent `T`, and lattice
  spacing `a` (from `mcp__lqcd_tools__get_ensemble_preset`) as plain variables
  at the top so collaborators can audit every analysis choice directly.
- **Inline physics preprocessing**: Write source-time shifting, folding, sign
  adjustments, and momentum averaging **inline** so each physics choice is
  transparent where it happens. Define callable functions only where required
  by `lsqfit` (i.e., fit model functions).

---

## 8-Step Analysis Workflow

```text
1. Load per-config C(t; t_src) from disk (.txt / .h5 / .npy)
2. Shift each config to common t_src = 0, then fold (mesons ONLY; NEVER fold baryons or 3pt)
3. Resample (jackknife/bootstrap) and construct gvar dataset (mean + full covariance)
4. Compute effective mass (cosh for folded mesons, log for unfolded / baryons)
5. Determine fit range (t_min scan) and covariance conditioning (SVD cut via svd_diagnosis)
6. Run correlated lsqfit:
   - Spectrum: multi-state C2 fit with log(dEk) positive energy-gap priors
   - Matrix elements: ratio method / summation method / simultaneous C2+C3 fit
   - Optional: dispersion relation E^2(p) = m^2 + c^2 p_hat^2 -> speed of light c
7. Audit diagnostics: chi2/dof in [0.5, 2.0], Q > 0.05, posterior narrower than prior, AIC
8. Convert lattice units to physical MeV via hbar*c / a with gvar error propagation
```

---

## Step 1: Preprocessing (Shift & Fold Per Configuration)

### Source-Time Shifting (Always First)
Shift every configuration to $t_\text{src} = 0$ **before** folding or averaging:

```python
# Standard roll (sufficient when PyQUDA already absorbs temporal APBC phase):
C_shifted = np.roll(C_raw, -t_src, axis=-1)

# If a contraction did NOT absorb the anti-periodic temporal phase for baryons,
# time slices rolling across the boundary flip sign:
# if t_src > 0:
#     C_shifted[..., T - t_src:] *= -1
```

### Correlator Folding (Mesons Only — Check Time-Reflection Sign!)
- **Mesons** (periodic BC, $(-1)^2 = +1$): determine the channel's
  time-reflection parity $\eta_T \in \{+1, -1\}$ BEFORE folding!
  - Identical source/sink operators ($\mathcal{O}_\text{snk} = \mathcal{O}_\text{src}$):
    $\eta_T = +1$ ($\cosh$-like, $C(T-t) = +C(t)$).
  - Mixed operators with opposite time-reversal parity (e.g., $\langle A_4 P^\dagger \rangle$):
    $\eta_T = -1$ ($\sinh$-like, $C(T-t) = -C(t)$). **NEVER fold with `+1`** —
    that cancels the signal identically to zero! Use `eta_T = -1` or leave
    unfolded.
  - Use modular backward indexing `(-np.arange(T // 2 + 1)) % T` so folding
    works identically for **both even and odd $T$**:
  $$C_\text{fold}(t) = \frac{1}{2}\left[C(t) + \eta_T\,C((-t)\bmod T)\right], \qquad t = 0, \dots, \lfloor T/2 \rfloor$$
  ```python
  eta_T = +1  # +1 for identical src/snk (cosh); -1 for time-reflection-odd mixed (sinh)
  idx_fwd = np.arange(T // 2 + 1)
  idx_bwd = (-idx_fwd) % T  # maps 0 -> 0, t -> T - t; safe for even AND odd T
  C_fold = 0.5 * (C_shifted[..., idx_fwd] + eta_T * C_shifted[..., idx_bwd])
  # Carry the SAME eta_T into make_c2_model(T, n_states, baryonic=False, eta_T=eta_T)!
  ```
- **Baryons** ($P^+$ projected, anti-periodic BC, $(-1)^3 = -1$): **DO NOT FOLD**
  — the backward signal at $T - t$ is the **opposite-parity partner** with a
  minus sign (see `lqcd-physics-spectrum`).
- **Three-point correlators $C_3(\tau, t_\text{sep})$**: **DO NOT FOLD** —
  shift $t_\text{src} \to 0$ only.
- **Sign check**: Standard local meson correlators with identical source/sink
  are positive; flip the overall sign if a convention produced $-C(t)$.

---

## Steps 2–7: Quick Reference & Detailed Modules

- **Resampling, `gvar`, effective mass, multi-state `C2` fits, `t_min` scan,
  and SVD cut**: see `references/resampling_and_2pt_fits.md`.
- **3pt matrix element extraction (ratio, summation, simultaneous `C2+C3`),
  dispersion relation, and fit diagnostics (`chi2/dof`, `Q`, `AIC`,
  prior-posterior shrink/pull)**: see `references/3pt_fits_and_diagnostics.md`.

### Key Method Selection Table (3pt Matrix Elements)

| Situation | Recommended Method |
|---|---|
| Quick check or single $t_\text{sep}$ | Ratio method (`R(tau, t_sep)`) |
| Multiple $t_\text{sep}$, moderate statistics | Summation method ($O(e^{-\Delta E t_\text{sep}})$ suppression) |
| High-precision extraction, excited states matter | Simultaneous `C2 + C3` multi-state fit |
| Non-zero momentum transfer or inelastic transition ($i \to f$) | General asymmetric ratio or two-channel simultaneous `C2_i + C2_f + C3` fit |

---

## Step 8: Scale Conversion to Physical Units

Convert fitted lattice masses $m_\text{lat}$ to MeV using the ensemble lattice
spacing $a$ (from `mcp__lqcd_tools__get_ensemble_preset` or collaboration scale
setting) with full `gvar` error propagation:

$$m_\text{phys}\;[\text{MeV}] = m_\text{lat} \times \frac{\hbar c}{a\;[\text{fm}]}, \qquad \hbar c = 197.3269804\;\text{MeV}\cdot\text{fm}$$

```python
import gvar as gv

a = gv.gvar(0.1052, 0.0002)         # fm (ensemble lattice spacing + uncertainty)
hbarc = 197.3269804                 # MeV * fm
m_phys = fit.p["dE0"] * hbarc / a   # gvar with propagated statistical + scale error
print(f"m = {m_phys} MeV")
```

---

## Core Pitfalls

1. **Forgetting to shift before folding**: Silently corrupts ensemble averages when `t_src` varies across configs.
2. **Wrong folding (baryon, 3pt, or time-reflection-odd meson)**: Never fold baryons or 3pt; for mixed mesons check $\eta_T = \pm 1$ and use `(-np.arange(T // 2 + 1)) % T` for odd-$T$ safety.
3. **Allowing unordered energy levels**: Always use `log(dE0)`, `log(dE1)`, ... positive-gap priors in `lsqfit`.
4. **Singular covariance ($N_\text{cfg} \lesssim N_\text{data}$)**: Always diagnose and apply `svdcut` via `gv.dataset.svd_diagnosis`.
5. **Dropping cross-momentum correlations**: Build one joint `gvar` dataset across momenta before fitting the dispersion relation.
6. **Forgetting relativistic $2\sqrt{E_f E_i}$ normalization & $Z_J$**: Ratio plateaus, summation slopes, and simultaneous fit `M00` extract the reduced matrix element $\widetilde{\mathcal{M}}_{00} = \langle f|J|i\rangle / (2\sqrt{E_f E_i})$; multiply by $2\sqrt{E_f E_i}$ before kinematic decomposition and renormalization $Z_J$.
