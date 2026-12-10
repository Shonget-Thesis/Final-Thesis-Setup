# Code and math guide: every component of the payload router

This guide maps each function of the prototype to the formula of Chapter 3 it implements, in the order of the
architecture: shared schedule, frozen backbone, router, calibrator. Symbols follow the chapter's notation table:
$\hat x_1$ is the teacher's endpoint estimate at the commit point $t_k$, $s_0$ the student draft, $n$ the number of
generated frames and $B = 100$ the number of mel bands. See the [README](README.md) for the file map.

## 1. Schedule and cost ([schedule.py](schedule.py))

**Teacher time grid** (`sway_grid`, `ROUTER_GRID`, `RELEASED_GRID`):
$$t_i = 1 - \cos\!\Big(\frac{\pi}{2}\cdot\frac{i}{N}\Big), \qquad N = 16 \text{ (released)},\; N = 8 \text{ (router)}.$$

**Candidate paths** (`CANDIDATE_PATHS`, `commit_time`): $k \in \mathcal K = \{2, 4, 6\}$ with
$t_2 = 0.0761$, $t_4 = 0.2929$, $t_6 = 0.6173$. These are the only 8-grid points that coincide with a point of the
student schedule $\tau \in \{0, 0.0761, 0.2929, 0.6173\}$ (`STUDENT_SCHEDULE`), so the student restarts at
$\tau_{k/2} = t_k$ (`finishing_taus(k)` returns $\tau_{k/2}, \dots, \tau_3$). The released system restarts at $j = 1$
(`RELEASED_TAUS`).

**Cost identity** (`cost`, `path_cost`): $C = 2e + u + n_s$, so
$$C(k) = 2(k+1) + 1 + (4 - k/2) = \tfrac32 k + 7 = 10,\ 13,\ 16, \qquad C_{\text{released}} = 2\cdot 9 + 0 + 3 = 21.$$

```python
def path_cost(k):
    return {"teacher": CFG_PASSES * (k + 1), "draft": 1, "student": len(finishing_taus(k)),
            "total": cost(k + 1, 1, len(finishing_taus(k)))}
```

## 2. Frozen backbone ([backbone/](backbone/))

**Teacher** ([teacher.py](backbone/teacher.py)). `guided_velocity` is classifier-free guidance with $\gamma = 2$,
two forward passes:
$$v = v_c + \gamma\,(v_c - v_u).$$
`run_path(tts, ctx, grid, k)` makes the Euler steps $x_{t_{i+1}} = x_{t_i} + (t_{i+1} - t_i)\,v$ for $i < k$ and
returns the endpoint estimate
$$\hat x_1(t_k) = x_{t_k} + (1 - t_k)\,v(x_{t_k}, t_k),$$
that is $k + 1$ guided evaluations. Its `on_step` callback sees every intermediate $\hat x_1(t_i)$ at no extra pass,
which is why one six-step run also yields the two- and four-step endpoints.

**Student** ([student.py](backbone/student.py)). Each step at level $\tau$:
$$\phi = (1-\tau)\,\varepsilon + \tau\,x, \qquad x \leftarrow \phi + (1-\tau)\,g(\phi, \tau),$$
with $\varepsilon$ seeded per input and level. `draft` is the step at $\tau_0 = 0$, where $\phi = \varepsilon_0$:
$$s_0 = \varepsilon_0 + g(\varepsilon_0, 0).$$
`finish(tts, ctx, payload, finishing_taus(k))` runs the $4 - k/2$ finishing steps.

**Inputs, duration and vocoder** ([conditioning.py](backbone/conditioning.py),
[duration_predictor.py](backbone/duration_predictor.py), [vocoder.py](backbone/vocoder.py)) repeat the released
preprocessing (RMS 0.3, token sequence, mask, seeded initial noise $x_{t_0}$) and decoding unchanged.

## 3. Router ([router/](router/))

### 3.1 Prompt SNR estimate ([prompt_snr.py](router/prompt_snr.py))

$$\hat S = \mathrm{clip}_{[0,50]}\!\left(10\log_{10}\frac{\bar E_{\text{top}}}{\bar E_{\text{bottom}}}\right)$$
over 25 ms frames every 10 ms: $\bar E_{\text{top}}$ is the mean energy of the loudest half, $\bar E_{\text{bottom}}$
of the quietest 10%. Computed on the prompt as given; 0 dB with fewer than two frames.

```python
energy = np.sort(np.mean(frames ** 2, axis=-1))
e_bottom = np.mean(energy[:max(1, round(0.10 * len(energy)))])     # quietest 10%
e_top = np.mean(energy[len(energy) // 2:])                         # loudest half
return float(np.clip(10.0 * np.log10((e_top + eps) / (e_bottom + eps)), 0.0, 50.0))
```

### 3.2 Quantile projection ([quantile_projection.py](router/quantile_projection.py))

$$Q(\hat x_1, s_0)_{t,b} = s_{0,b,(\operatorname{rank}_b(t))}$$
In every band the draft's sorted values are placed at the teacher's time ranks (ties broken by frame order).

```python
def quantile_projection(teacher_gen, student_gen):
    order = np.argsort(teacher_gen, axis=0, kind="stable")            # frames from quietest to loudest, per band
    out = np.empty_like(student_gen)
    np.put_along_axis(out, order, np.sort(student_gen, axis=0, kind="stable"), axis=0)
    return out                                                        # out[order[j], b] = s_0,b,(j)
```

The PyTorch branch computes the same thing with `ranks = argsort(order)` and `gather(sorted_draft, 0, ranks)`.

*Worked band (Appendix A).* Draft $s_{0,b} = (-3.8, -1.2, -4.0, -2.1)$, teacher $\hat x_{1,b} = (-1.9, -0.8, -1.1, -2.2)$.
The teacher's ranks are $(2, 4, 3, 1)$, the draft's sorted values $(-4.0, -3.8, -2.1, -1.2)$, so
$Q_b = (-3.8, -1.2, -2.1, -4.0)$: the loudest teacher frame receives the loudest draft value. (Checked in
`test_prototype_router.py`.)

`quantile_payload(teacher_endpoint, student_draft, prompt_len)` builds the full payload: the draft's prompt frames,
then $Q$ on the generated frames.

**Why it removes copied noise** (Proposition "Invariance and maximality"): a recording condition acts on each band
as $g_b(z) = \tfrac12\log(h_b e^{2z} + \nu_b)$, which is strictly increasing, so it never changes the ranks and
$Q(g(\hat x_1), s_0) = Q(\hat x_1, s_0)$.

### 3.3 Invariant residual ([invariant_residual.py](router/invariant_residual.py))

$$r(\hat x_1, s_0) = \frac{\lVert \hat x_1 - Q(\hat x_1, s_0)\rVert_M}{\lVert \hat x_1\rVert_M + \epsilon},
\qquad \lVert \hat x_1 - Q\rVert_M^2 = \sum_{b=1}^{B}\sum_{j=1}^{n}\big(\hat x_{1,b,(j)} - s_{0,b,(j)}\big)^2
= n\sum_b W_2^2(\hat\mu_b, \hat\nu_b).$$

```python
q = quantile_projection(t, s)
return float(np.linalg.norm(t - q) / (np.linalg.norm(t) + eps))     # eps = 1e-12
```

| Math | Python |
| :--- | :--- |
| $\hat x_1$, $s_0$ (generated frames) | `t`, `s` |
| $Q(\hat x_1, s_0)$ | `quantile_projection(t, s)` |
| $\lVert\cdot\rVert_M$ | `np.linalg.norm` over all frames and bands |

$r = 0$ exactly when each teacher band is a reordering in time of the draft's band, so timing alone never raises
it. `band_residuals` is a display diagnostic only: the same ratio within 8 groups of adjacent bands.

### 3.4 Routing rule ([routing_rule.py](router/routing_rule.py))

$$\pi_{k,\lambda}(x) = \begin{cases} Q(\hat x_1, s_0) & \text{if } \hat S < \theta \text{ or } r > \lambda,\\
\hat x_1 & \text{otherwise,}\end{cases}\qquad \theta = 20\text{ dB}.$$

```python
def decide(prompt_snr, residual, lam_r, gate_db=SNR_GATE_DB):
    project = float(prompt_snr) < float(gate_db) or float(residual) > float(lam_r)
    return PROJECTED_PAYLOAD if project else TEACHER_PAYLOAD          # "CPQH" / "CPH8" in the records
```

`trigger` names which test fired (`snr`, `residual`, `both`, `none`); `evaluate` adds the cost of path $k$ and the
savings $1 - C(k)/21$ and $1 - C(k)/30$ (38.1% and 56.7% for $k = 4$). Both inequalities are strict, and raising
$\lambda$ can only move inputs to the teacher payload (Proposition "Monotone routing").

## 4. Calibrator ([calibration/](calibration/))

### 4.1 Quality-failure rule ([failure_rule.py](calibration/failure_rule.py))

$$F(x,y) = 1 \iff \mathrm{WER} > c \;\lor\; \mathrm{SIM} < s_{\min} \;\lor\; \mathrm{UTMOS} < u_{\min}, \qquad c = 12.5\%,$$
$$s_{\min}, u_{\min} = q_{0.05}\{\text{released system on clean development prompts}\}, \qquad
e(x,k,\lambda) = F\big(x, y_{k,\lambda}\big)\big(1 - F(x, y_{\text{ref}})\big).$$

`quality_floors` gives $s_{\min} = 0.8482$, $u_{\min} = 3.4031$ on the pilot's records (Appendix A).

### 4.2 Learn-Then-Test selection ([learn_then_test.py](calibration/learn_then_test.py))

For each path $k$, thresholds $\Lambda = \{0.00, 0.05, \dots, 1.00\}$ are tested in that fixed order (most projection
first). With $n\hat R_{k,g}$ excess failures among $n$ calibration inputs (`count_excess_failures`):
$$p_{k,g} = \P\big(\mathrm{Bin}(n, \alpha) \le n\hat R_{k,g}\big) = \sum_{i=0}^{n\hat R_{k,g}} \binom{n}{i}\alpha^i(1-\alpha)^{n-i},$$
accepted when $p_{k,g} \le \delta/|\mathcal K| = 0.0333$; the test of a path stops at the first rejection
(`fixed_sequence_test`). `select_path_and_threshold` returns the least costly path with an accepted threshold and its
last accepted threshold, or `None` (use the released system). Then $\P(R(\hat k, \hat\lambda_r) \le \alpha) \ge 1 - \delta$.

```python
for lam in grid:                                                     # fixed order
    failures = count_excess_failures(records, k, lam, theta_db)
    p = p_value(failures, n, alpha)                                   # exact binomial tail
    if p > level:                                                     # level = delta / |K|
        break
    accepted = lam
```

| Check (Chapter 3) | Function | Value |
| --- | --- | --- |
| Minimum calibration size with zero failures, $(1-\alpha)^n \le \delta/|\mathcal K|$ | `minimum_calibration_size()` | 67 (45 for one path) |
| Most excess failures still accepted, $n = 200$, $\alpha = 0.05$ | `max_accepted_failures(200)` | 4 |
| $\P(\mathrm{Bin}(200, 0.05) \le 4)$ and $\le 5$ | `p_value(4, 200)`, `p_value(5, 200)` | 0.0264, 0.0623 |

A calibration record holds one input's $\hat S$, $r^{(k)}$ and the failure outcomes of both payloads of every path and
of the released system, so the router's outcome for any $(k, \lambda)$ is read from it without generating speech
again.

### 4.3 Development presets ([development_presets.py](calibration/development_presets.py))

The demo's thresholds come from the feasibility pilot, not from 4.2. `calibrate_pilot_threshold` tests thresholds
from $\lambda = \infty$ downwards on $n = 30$ clean development prompts and counts *unnecessary* projections
(projected although UTMOS does not rise by more than 0.30):
$$k_{\text{err}}(\lambda) = \sum_{x\,\in\,\text{clean}} \mathbb{1}\big[(\hat S < \theta \lor r > \lambda) \land \lnot\,\text{needed}(x)\big],
\qquad \text{accept while } \P\big(\mathrm{Bin}(30, \alpha) \le k_{\text{err}}\big) \le \delta.$$
With $\alpha = 0.15$ and one wrong flag, $\binom{30}{0}0.85^{30} + \binom{30}{1}0.15\cdot0.85^{29} = 0.048$, which
gives the `ltt_15` preset $\lambda_r = 0.3416$. Because its risk, order and data differ from 4.2, the page labels
these thresholds as development presets.

## 5. Assembly ([pipeline.py](pipeline.py))

`Pipeline.synthesize(..., k, lam_r)` runs the chapter's generation algorithm: $\hat S$, draft $s_0$, $k$ teacher
steps to $\hat x_1$, $Q$ and $r$, the routing rule, $4 - k/2$ student steps, vocoder. `Pipeline.released_system` is
the released sampler (16-interval grid to $t_8$, student from $j = 1$, 21 passes), used as the comparison and as the
fallback when calibration selects nothing.
