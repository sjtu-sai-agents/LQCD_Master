# 3pt Matrix Element Fits, Dispersion Relation & Fit Diagnostics

---

## 1. Three-Point Matrix Element Extraction & Relativistic Normalization

Remember: shift $t_\text{src} \to 0$ per configuration, and **NEVER fold** $C_3(\tau, t_\text{sep})$.

**Normalization convention (consistent with `lqcd-physics-spectrum`)**:
With relativistic state normalization $\langle n,\vec{p} | m,\vec{q}\rangle = 2 E_n V\,\delta_{\vec{p}\vec{q}}\delta_{nm}$:
- $C_2(t) = \sum_n \frac{|Z_n|^2}{2 E_n} e^{-E_n t} + \dots = \sum_n |\tilde{Z}_n|^2 e^{-E_n t} + \dots$, where $\tilde{Z}_n \equiv Z_n / \sqrt{2 E_n}$.
- $C_3(\tau, t_\text{sep}) = \sum_{n,m} \frac{Z_n^f (Z_m^i)^*}{4 E_n^f E_m^i} \langle n,\vec{p}_f | J | m,\vec{p}_i \rangle\,e^{-E_n^f(t_\text{sep}-\tau)} e^{-E_m^i\tau} = \sum_{n,m} \tilde{Z}_n^f\,\widetilde{\mathcal{M}}_{nm}\,(\tilde{Z}_m^i)^*\,e^{-E_n^f(t_\text{sep}-\tau)} e^{-E_m^i\tau}$.
- All three methods below (ratio plateau, summation slope, and simultaneous fit `M00`) extract the **reduced matrix element**:
  $$\widetilde{\mathcal{M}}_{00} \equiv \frac{\langle 0, \vec{p}_f | J | 0, \vec{p}_i \rangle}{2\sqrt{E_0^f\,E_0^i}} \qquad \Longrightarrow \qquad \mathcal{M}_{00} \equiv \langle 0, \vec{p}_f | J | 0, \vec{p}_i \rangle = 2\sqrt{E_0^f\,E_0^i}\,\widetilde{\mathcal{M}}_{00}$$
  *(up to overlap phases, which equal $+1$ for elastic channels or real positive overlaps; for elastic channels, $2\sqrt{E_0^f E_0^i} = 2 E_0$).*

### 1a. Ratio Method (Model-Independent Plateau)

General formula (works for elastic AND inelastic transitions $i \to f$ at arbitrary momenta):

$$R(\tau, t_\text{sep}) = \frac{C_3(\tau, t_\text{sep})}{C_2^\text{snk}(t_\text{sep})} \sqrt{\frac{C_2^\text{src}(t_\text{sep}-\tau)\,C_2^\text{snk}(\tau)\,C_2^\text{snk}(t_\text{sep})}{C_2^\text{snk}(t_\text{sep}-\tau)\,C_2^\text{src}(\tau)\,C_2^\text{src}(t_\text{sep})}} \;\xrightarrow{\;\text{plateau}\;}\; \widetilde{\mathcal{M}}_{00} = \frac{\langle 0,\vec{p}_f | J | 0,\vec{p}_i \rangle}{2\sqrt{E_0^f E_0^i}}$$

For the zero-momentum elastic case ($C_2^\text{src} = C_2^\text{snk} \equiv C_2$), the square root equals 1: $R(\tau, t_\text{sep}) = C_3(\tau, t_\text{sep}) / C_2(t_\text{sep}) \to \widetilde{\mathcal{M}}_{00} = \mathcal{M}_{00} / (2 E_0)$.

```python
import gvar as gv
import lsqfit
import numpy as np

R = np.array([
    C3[tau] / C2_snk[t_sep] * gv.sqrt(
        C2_src[t_sep - tau] * C2_snk[tau] * C2_snk[t_sep]
        / (C2_snk[t_sep - tau] * C2_src[tau] * C2_src[t_sep])
    )
    for tau in tau_arr
])
M_tilde_ratio = lsqfit.wavg(R[delta:-delta])            # reduced matrix element
M_rel_ratio = 2.0 * gv.sqrt(E0_snk * E0_src) * M_tilde_ratio  # <f|J|i>
```

### 1b. Summation Method ($O(e^{-\Delta E\,t_\text{sep}})$ Suppression)

Sum $R(\tau, t_\text{sep})$ over $\tau \in [\delta, t_\text{sep} - \delta]$ across multiple separations $t_\text{sep}$:

$$S(t_\text{sep}) = \sum_{\tau=\delta}^{t_\text{sep}-\delta} R(\tau, t_\text{sep}) = c_0 + \widetilde{\mathcal{M}}_{00}\,t_\text{sep} + O\!\left(e^{-\Delta E\,t_\text{sep}}\right)$$

```python
S_arr = np.array([sum(R_dict[ts][delta:ts - delta + 1]) for ts in t_seps])
fit_sum = lsqfit.nonlinear_fit(
    data=(np.array(t_seps), S_arr),
    fcn=lambda t, p: p["c0"] + p["M_tilde"] * t,
    prior={"c0": gv.gvar(0, 10), "M_tilde": gv.gvar(0, 10)},
)
M_tilde_sum = fit_sum.p["M_tilde"]                      # reduced matrix element
M_rel_sum = 2.0 * gv.sqrt(E0_snk * E0_src) * M_tilde_sum      # <f|J|i>
```

### 1c. Simultaneous Multi-State `C2 + C3` Fit

Shares energies $E_n$ and reduced overlaps $\tilde{Z}_n \equiv Z_n / \sqrt{2 E_n}$
between $C_2$ and $C_3$, explicitly modeling excited-state contamination.
The template below assumes **identical source and sink interpolating operators**
($\mathcal{O}_\text{snk} = \mathcal{O}_\text{src}$, elastic $f = i$, so meson
$C_2$ has $\eta_T = +1$ $\cosh$ symmetry and real squared overlap $\tilde{Z}_n^2$;
`p["M00"]` is $\widetilde{\mathcal{M}}_{00} = \langle 0|J|0\rangle / (2 E_0)$):

```python
def make_c2c3_model(T, n_states, t_seps, baryonic=False):
    """Simultaneous elastic C2 + C3 fit for identical source/sink interpolators.

    Requires O_snk == O_src (shared real Ztilde_i^2 in C2 and eta_T = +1 for
    mesons). For mixed source/sink operators (e.g., eta_T = -1 <A_4 P^dag>) or
    inelastic transitions (i != f), introduce distinct Ztilde_snk and Ztilde_src
    overlap parameters instead of Ztilde_i**2.
    """
    def model(data, p):
        result = {}
        t2 = data["t2"]
        c2 = 0
        E_list = []
        E = 0
        for i in range(n_states):
            E = E + p[f"dE{i}"]
            E_list.append(E)
            if baryonic:
                c2 += p[f"Ztilde{i}"] ** 2 * np.exp(-E * t2)
            else:
                c2 += p[f"Ztilde{i}"] ** 2 * (np.exp(-E * t2) + np.exp(-E * (T - t2)))
        if baryonic:
            Eb = 0
            for i in range(n_states):
                Eb = Eb + p[f"dEb{i}"]
                c2 += p[f"Ab{i}"] * np.exp(-Eb * (T - t2))
        result["c2"] = c2

        for ts in t_seps:
            tau = data[f"tau_{ts}"]
            c3 = 0
            for n in range(n_states):
                for m in range(n_states):
                    c3 += (
                        p[f"Ztilde{n}"] * p[f"M{n}{m}"] * p[f"Ztilde{m}"]
                        * np.exp(-E_list[n] * (ts - tau))
                        * np.exp(-E_list[m] * tau)
                    )
            result[f"c3_{ts}"] = c3
        return result
    return model

# Convert fitted reduced matrix element M00 to relativistic <0|J|0>:
# M_rel = 2.0 * fit.p["dE0"] * fit.p["M00"]            # elastic (f == i)
# M_rel = 2.0 * gv.sqrt(E0_snk * E0_src) * fit.p["M00"]  # transition (f != i)
```

- For **mixed source/sink operators** (including time-reflection-odd $\eta_T = -1$
  channels) or **inelastic transitions** ($i \neq f$, e.g., $B \to D$, $\Lambda \to p$),
  never reuse a single `Ztilde{i}**2`: fit separate `c2_src` / `c2_snk` (or
  mixed `Ztilde_snk * Ztilde_src * (exp(-E*t) + eta_T * exp(-E*(T-t)))`) with
  distinct overlap parameters `(Ztilde_src, Ztilde_snk)` and spectra `(dE_src, dE_snk)`.
- Inform `prior["M00"]` from the ratio plateau (`gv.gvar(R_plateau_est, 1.0)`),
  and set broad `gv.gvar(0, 1)` priors on excited transition terms `M01, M10, M11`.
- Apply the $2\sqrt{E_0^f E_0^i}$ factor to recover the relativistically
  normalized bare matrix element $\mathcal{M}_{00} = \langle f | J | i \rangle$,
  then apply kinematic prefactors and operator renormalization $Z_J$.

---

## 2. Dispersion Relation & Speed of Light

Lattice momenta on a periodic spatial extent $L$:

$$p_i = \frac{2\pi n_i}{L}, \qquad \hat{p}_i = 2\sin\!\left(\frac{\pi n_i}{L}\right)$$

1. Average $C_2(\vec{n}, t)$ over cubic-symmetry-equivalent momenta before fitting.
2. Keep extracted energies $E(\vec{n})$ in a joint `gvar` dataset to preserve cross-momentum correlations.
3. Fit the lattice-improved dispersion relation $E^2(\vec{n}) = m^2 + c^2 \sum_i \hat{p}_i^2$ (add $+ c_4 (\hat{p}^2)^2$ if discretization effects are visible):

```python
p2_hat = np.array([sum(4 * np.sin(np.pi * ni / L) ** 2 for ni in nvec) for nvec in momenta_n])
E2 = np.array([E ** 2 for E in energies])

fit_disp = lsqfit.nonlinear_fit(
    data=(p2_hat, E2),
    fcn=lambda x, p: p["m"] ** 2 + p["c2"] * x,
    prior={"m": gv.gvar(gv.mean(energies[0]), 0.1), "c2": gv.gvar(1.0, 0.5)},
)
c = fit_disp.p["c2"] ** 0.5  # should be consistent with 1 in the continuum limit
```

---

## 3. Mandatory Fit Quality Diagnostics

Audit **all five** diagnostics after every fit:

| Diagnostic | Healthy Range | Action if Failed |
|---|---|---|
| $\chi^2 / \text{dof}$ | $0.5 \text{ – } 2.0$ | Adjust $t_\min$, `n_states`, or `svdcut` |
| $Q$-value (`fit.Q`) | $> 0.05$ | Increase $t_\min$ or check covariance conditioning |
| Shrinkage (`sdev(post)/sdev(prior)`) | $< 1$ (significantly narrowed) | If $\approx 1$, data is not constraining that parameter |
| Pull (`|mean(post)-mean(prior)|/sdev(prior)`) | $\lesssim 2$ | Check for overly tight or biased prior |
| AIC (`fit.chi2 + 2 * fit.p.size`) | Lower is better | Compare $N$-state vs. $(N+1)$-state fits |

```python
def print_diagnostics(fit, prior):
    print(f"chi2/dof = {fit.chi2 / fit.dof:.2f},  Q = {fit.Q:.3f}")
    print(f"AIC = {fit.chi2 + 2 * fit.p.size:.1f}")
    for key, pr in prior.items():
        if key not in fit.p:
            continue
        po = fit.p[key]
        pull = abs(gv.mean(po) - gv.mean(pr)) / gv.sdev(pr)
        shrink = gv.sdev(po) / gv.sdev(pr)
        print(f"  {key:12s}: {po}  (pull={pull:.2f}, shrink={shrink:.2f})")
```
