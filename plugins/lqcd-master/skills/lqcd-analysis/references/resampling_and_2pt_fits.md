# Resampling, `gvar` Datasets & Multi-State `C2` Fits

*(Note: Helper snippets below document each algorithm cleanly. In generated
analysis scripts, inline preprocessing steps while keeping `lsqfit` callable
models as plain functions.)*

---

## 1. Jackknife Resampling & `gvar` Construction

```python
import gvar as gv
import numpy as np

# Leave-one-out jackknife resamples for data of shape (N_cfg, ...)
def jackknife_resample(data):
    n = data.shape[0]
    total = data.sum(axis=0)
    return (total[np.newaxis] - data) / (n - 1)

# Method 1 (simplest): direct gvar dataset from per-config array (N_cfg, T)
C_gvar = gv.dataset.avg_data(C_all)

# Method 2 (explicit control): build gvar from jackknife resamples
def make_gvar_jackknife(jk_samples):
    n = jk_samples.shape[0]
    mean = jk_samples.mean(axis=0)
    cov = np.cov(jk_samples.reshape(n, -1).T, ddof=0) * (n - 1)
    return gv.gvar(mean.ravel(), cov).reshape(mean.shape)
```

### Two Error-Propagation Workflows

- **Workflow A — `gvar` native (preferred)**: Build `C_gvar` once and pass it
  through `lsqfit`; all correlations and uncertainties propagate automatically.
- **Workflow B — jackknife refit** (for non-differentiable downstream steps
  such as model selection or thresholding): fit each jackknife sample using the
  **full-sample covariance** (varying only the mean):
  ```python
  jk = jackknife_resample(C_all)
  cov = np.cov(C_all[:, t_min:t_max + 1].T) / C_all.shape[0]
  masses = []
  for i in range(len(jk)):
      y_i = gv.gvar(jk[i, t_min:t_max + 1], cov)
      fit_i = lsqfit.nonlinear_fit(data=(t, y_i), fcn=model, prior=prior)
      masses.append(gv.mean(fit_i.p["dE0"]))
  m_mean = np.mean(masses)
  m_err = np.sqrt((len(masses) - 1) * np.var(masses))
  ```

---

## 2. Effective Mass (Visual Diagnostic)

- **Cosh effective mass** (time-reflection-even $\eta_T = +1$ folded mesons, length `T // 2 + 1`; for odd $\eta_T = -1$ channels use log effective mass at $t \ll T/2$ or solve the $\sinh$ ratio):
  ```python
  m_eff = []
  for t in range(1, len(C_gvar) - 1):
      ratio = (C_gvar[t - 1] + C_gvar[t + 1]) / (2 * C_gvar[t])
      m_eff.append(np.arccosh(ratio) if gv.mean(ratio) > 1 else None)
  ```
- **Log effective mass** (unfolded correlators & baryons):
  ```python
  m_eff = np.log(C_gvar[:-1] / C_gvar[1:])
  ```
  *(On a discrete lattice, the leading excited-state contamination of
  $m_\text{eff}^\text{log}(t) = \log[C(t)/C(t+1)]$ is
  $E_0 + (A_1 / A_0)(1 - e^{-\Delta E}) e^{-\Delta E\,t}$, reducing to
  $(A_1/A_0)\Delta E\,e^{-\Delta E\,t}$ only in the small-gap limit.)*
Use `gv.mean(...)` and `gv.sdev(...)` to inspect plateau values and plot error bars.

---

## 3. Multi-State `C2` Fit Model & Positive-Gap Priors

Enforce strict energy ordering $E_0 = \Delta E_0$, $E_n = E_{n-1} + \Delta E_n$
($\Delta E_k > 0$) by using `log(dEk)` keys in the `lsqfit` prior dictionary:

```python
import lsqfit

def make_c2_model(T, n_states, baryonic=False, eta_T=1):
    """Multi-state C2 fit model.

    For mesons (baryonic=False), pass the SAME time-reflection parity sign
    eta_T in {+1, -1} used during folding (+1 for identical src/snk cosh
    channels; -1 for time-reflection-odd mixed channels such as <A_4 P^dag>).
    """
    def model(t, p):
        ans = 0
        E = 0
        for i in range(n_states):
            E = E + p[f"dE{i}"]
            A = p[f"A{i}"]
            if baryonic:
                ans += A * np.exp(-E * t)
            else:
                ans += A * (np.exp(-E * t) + eta_T * np.exp(-E * (T - t)))
        if baryonic:
            Eb = 0
            for i in range(n_states):
                Eb = Eb + p[f"dEb{i}"]
                ans += p[f"Ab{i}"] * np.exp(-Eb * (T - t))
        return ans
    return model

def make_c2_prior(m_eff_est, n_states, baryonic=False, gap=0.4):
    prior = {"log(dE0)": gv.gvar(np.log(m_eff_est), 0.5)}
    for i in range(1, n_states):
        prior[f"log(dE{i})"] = gv.gvar(np.log(gap), 0.5)
    for i in range(n_states):
        prior[f"A{i}"] = gv.gvar(0, 10)
    if baryonic:
        prior["log(dEb0)"] = gv.gvar(np.log(m_eff_est + 0.3), 0.5)
        for i in range(1, n_states):
            prior[f"log(dEb{i})"] = gv.gvar(np.log(gap), 0.5)
        for i in range(n_states):
            prior[f"Ab{i}"] = gv.gvar(0, 10)
    return prior
```

---

## 4. `t_min` Scan & SVD Covariance Conditioning

```python
# 1. Automated SVD cut diagnosis (essential when N_cfg <= ~3 * N_data)
s = gv.dataset.svd_diagnosis(C_all[:, t_min:t_max + 1])
svdcut = s.svdcut

# 2. Scan t_min for plateau stability
results = []
for tmin in range(2, T // 4):
    t = np.arange(tmin, t_max + 1)
    y = C_gvar[tmin:t_max + 1]
    fit = lsqfit.nonlinear_fit(data=(t, y), fcn=model, prior=prior, svdcut=svdcut)
    results.append(dict(tmin=tmin, m0=fit.p["dE0"], chi2_dof=fit.chi2 / fit.dof, Q=fit.Q))
```

**Fit-range selection criteria** (apply in order):
1. $Q > 0.05$ (statistically acceptable fit).
2. Stability: $|m(t_\min) - m(t_\min + 1)| < \sigma_m$.
3. Prefer the smallest qualifying $t_\min$ (maximizes statistical power), cross-checked with AIC.
4. Cross-check correlated vs. uncorrelated (`udata`) fits: central values should agree; if covariance is ill-conditioned, increase `svdcut` per `svd_diagnosis`.
