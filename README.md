# Model Risk in VaR / ES Estimation

Bootstrap confidence intervals for GARCH-t Value-at-Risk and Expected Shortfall.

- **Part 1 (pilot, done):** simulation study on data with a known truth. Which bootstrap interval has the right coverage, how wide is it, and how does this depend on the sample size N?
- **Part 2 (not started):** rolling-window study on real data (WIG20, S&P 500), backtesting and model-risk-adjusted VaR.

> **Status:** Part 1 results are complete and reproducible. Items marked `TODO` are still open.

---

## 1. Research question

A VaR or ES figure from a fitted GARCH model is a point estimate. How uncertain is it, and can bootstrap confidence intervals quantify that uncertainty reliably? Part 1 answers this where the true value is known, so the **coverage** of a nominal 95% interval can be measured directly.

Risk measures (losses are reported as positive numbers):

| Measure | Level |
|---|---|
| VaR | 99% |
| ES | 97.5% |
| Confidence interval | 95%, percentile method |

The target is the true one-step-ahead VaR / ES at T+1, conditional on the simulated path.

---

## 2. Design of the simulation study

### 2.1 Data-generating process

GARCH(1,1) with zero mean, returns in percent, target variance 1:

```
r_t = sigma_t * z_t,    sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2
omega = target_var * (1 - alpha - beta)
```

- `z_t` are standardized Student-t innovations (unit variance, scaled by `sqrt((nu-2)/nu)`).
- Because `sigma_{T+1}^2` follows from the path and the parameters, the true VaR/ES has a closed form (`true_var_es`).
- A misspecified world uses skewed-t innovations (`lambda = -0.4`) with a closed-form truth (`skewt_true_var_es`), while the fitted model still assumes symmetric t.
- The simulator is hand-written (`simulate.py`). `arch` is used only for estimation.

### 2.2 Estimation

`fit_garch_t` fits a zero-mean GARCH(1,1) with Student-t errors using `arch`. It returns the parameters, standardized residuals and a convergence flag (`convergence_flag == 0`). Paths whose fit does not converge are skipped and counted (`n_valid`).

The forecast variance `sigma_{T+1}^2` of every bootstrap replicate is computed by running the recursion with the replicate's parameters over the **original** return history (`conditional_sigma2_next`), i.e. the forecast stays conditional on the observed data.

### 2.3 Bootstrap methods

Each method draws `B` replicates, refits GARCH-t on each, recomputes VaR/ES, and takes the 2.5% and 97.5% percentiles.

| Method | Innovations in the replicate |
|---|---|
| `parametric` | Simulated from the fitted Student-t model |
| `residual` | Standardized residuals, centred, resampled with equal probabilities |
| `bayesian` | Dirichlet(1,...,1) weights over the residuals in every replicate; the weighted pool is standardized (weighted mean 0, variance 1); resampled with the drawn weights |

Replicates whose refit does not converge are discarded and counted in `n_failed`.

### 2.4 Quantile mode

Each method is evaluated with two ways of turning a fitted model into VaR/ES:

- **theoretical:** Student-t quantile / ES formula with the estimated `nu`;
- **empirical:** empirical quantile and tail mean of the standardized residuals (filtered-historical-simulation style).

This gives 3 methods x 2 modes = 6 interval variants per risk measure.

### 2.5 Coverage experiment

For each world and sample size N, `coverage_metrics` simulates R paths (path seeds from `SeedSequence(seed).spawn(R)`), fits the model and runs all methods and modes **on the same paths**. For each path it records whether the interval contains the true value, the absolute width and the relative width (width / true value). Summaries are means over valid paths.

### 2.6 Worlds and N grid

| World (label in figures) | alpha | beta | nu | Innovations | burn-in | N grid | Seeds | R per seed | Pooled R | B |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline (`baza`) | 0.08 | 0.90 | 6 | t | 500 | 250, 500, 1000, 2500, 4000 | 43 | 500 | 500 | 499 |
| WIG20-like (`jak WIG20`) | 0.06 | 0.93 | 8 | t | 1000 | 500, 1000, 2500 | 43, 44 | 200 | 400 | 199 |
| S&P 500-like (`jak S&P 500`) | 0.13 | 0.86 | 6 | t | 1000 | 500, 1000, 2500 | 43, 44 | 200 | 400 | 199 |
| skew-t (`skew-t (baza)`) | 0.08 | 0.90 | 6 | skew-t, lambda = -0.4 | 500 | 500, 1000, 2500 | 43, 44 | 200 | 400 | 199 |

`TODO:` state how the WIG20-like and S&P 500-like parameters were chosen (calibrated to data or only stylized).

Figure labels are in Polish: `baza` = baseline, `jak WIG20` = WIG20-like.

Seeds 43 and 44 draw independent paths with identical settings; `collect_results.py` pools their hits and path counts, so the pooled coverage equals that of a single run with R = 400.

### 2.7 Why this N grid, and how it connects to Part 2

- **Baseline, full grid 250-4000:** separates finite-sample error from structural error. If coverage approaches nominal as N grows, the problem is sample size; if it does not (skew-t), more data will not help. It also gives the empirical width law (width ~ 1/sqrt(N)).
- **WIG20-like, S&P 500-like, skew-t: N = 500, 1000, 2500 only.** In Part 2, N is the length of the rolling estimation window. These three values are the window lengths considered there, so these worlds check that the method choice made in the baseline is robust at exactly those lengths. N = 250 would leave about 2.5 tail observations for 99% VaR and N = 4000 exceeds any window used in Part 2, so neither was run for these worlds.

---

## 3. Results (Part 1)

Full numbers are in `results/wyniki_symulacji.csv` (one row per world, N, method, quantile mode, risk measure; includes hits, pooled path count and a binomial p-value against 0.95). Figures are in `results/figures/`.

Grey band in the coverage figure: nominal 95% +/- 1.96 * sqrt(0.95 * 0.05 / n_paths), about +/-1.9 pp for R = 500 and +/-2.1 pp for R = 400. A point inside the band is consistent with 95% coverage; it does not prove it.

Values below are approximate (read off the figures, about +/-0.005). `TODO:` regenerate the table from the CSV.

**Main findings**

1. **Theoretical quantile under-covers and is not robust.** In the baseline, coverage rises from about 0.88 (N = 250) to 0.93-0.945 (N >= 2500) and stays below nominal. In the WIG20-like and S&P 500-like worlds it stays at about 0.90-0.93 for every N. In the skew-t world it collapses with N (about 0.35 at N = 500, 0.07 at N = 1000, about 0 at N = 2500): the interval shrinks around a biased estimate.
2. **Parametric bootstrap fails under misspecification, even with the empirical quantile** (about 0.5, 0.2 and about 0 at N = 500, 1000, 2500 for skew-t). Its replicates are generated from the fitted symmetric t model, so the skewness of the real residuals never enters. Residual and Bayesian bootstraps resample the observed residuals and survive.
3. **Empirical quantile is closer to nominal or conservative, at the cost of width.** For VaR it often reaches or exceeds 95%. For ES at small N it under-covers (residual-empirical, baseline: about 0.84 at N = 250, 0.86 at N = 500), because ES 97.5% rests on very few tail observations.
4. **Bayesian vs residual (both empirical).** Approximate coverage at N = 1000:

   | World | VaR resid. | VaR Bayes. | ES resid. | ES Bayes. |
   |---|---|---|---|---|
   | baseline | 0.93 | 0.97 | 0.90 | 0.94 |
   | WIG20-like | 0.94 | 0.97 | 0.91 | 0.95 |
   | S&P 500-like | 0.91 | 0.97 | 0.89 | 0.925 |
   | skew-t | 0.91 | 0.955 | 0.885 | 0.915 |

   Residual-empirical under-covers ES by 4-6 pp in all four worlds. Bayesian-empirical is inside or close to the band, and conservative for VaR.
5. **Width.** Relative CI width scales as about 1/sqrt(N) in all worlds. At N = 1000 it is about 0.25 (theoretical), 0.33-0.34 (residual-empirical) and 0.40-0.42 (Bayesian-empirical) for VaR; Bayesian intervals are about 15-25% wider than residual ones. Narrow intervals are not better by themselves: in the skew-t world the narrowest intervals have the lowest coverage.
6. **Convergence.** On a small diagnostic (10 baseline paths per N in {250, 500, 1000}, B = 99) no bootstrap refit failed for any method. In the full run all paths converged (`n_paths` = R at every point).

---

## 4. Limitations

- **Monte Carlo noise.** Differences of 1-3 pp between methods or between neighbouring N values are within noise, especially in the R = 400 worlds. Trends over N in those worlds are indicative only.
- **R and B differ across worlds** (baseline R = 500, B = 499; other worlds R = 400 pooled, B = 199). Within a world all N, methods and modes share the same R and B. A smaller B tends to give slightly narrower percentile intervals; the size of this effect was not measured here.
- **Worlds differ in several parameters at once** (alpha, beta, nu, burn-in). Comparisons between worlds are descriptive; no effect is attributed to a single parameter such as persistence (alpha + beta is 0.98 in the baseline and 0.99 in the other two t-worlds).
- **Failed refits** were checked only on a small diagnostic in the baseline world; `n_failed` is not stored in the saved results.
- **The simulation is stationary and GARCH(1,1) only.** It does not capture regime changes in real windows or GJR asymmetry (relevant for Part 2).
- **Percentile intervals only.** No bias correction or studentization.
- **Levels.** Findings refer to VaR 99% and ES 97.5%.
- `TODO:` tests (see section 7) and any unit checks of `true_var_es` against a large simulation.

---

## 5. Provisional decisions for Part 2

Selection criteria: (a) coverage inside the Monte Carlo band at the smallest N possible in all worlds, (b) robustness to misspecification, (c) width at comparable coverage, plus computational cost (see below).

- **Method:** Bayesian bootstrap with empirical quantile. Parametric is rejected on (b); theoretical quantile is rejected on (b); residual-empirical under-covers ES. Residual-empirical is kept as a comparison.
- **Main window:** N = 1000, the smallest N at which the chosen method is inside or near the band for both VaR and ES in all four worlds. N = 500 and 2500 are robustness windows.
- **Open points:** cost of one window (`TODO:` measure the time of one B = 199 bootstrap for N = 500, 1000, 2500); stability of parameters across windows and the number of out-of-sample observations (to be checked on real data).

These choices are provisional.

---

## 6. Part 2 plan (real data)

Not started.

1. `data_loader.py`: daily WIG20 and S&P 500 returns, cached locally, with documented dates and cleaning; the sample must include a crisis period.
2. `rolling_var_es_ci()`: window about 1000 days, refit every 10-20 days, GARCH-t (and GJR-t, `TODO:` decide scope; the current estimator is GARCH(1,1) only), bootstrap intervals for VaR/ES at each refit; store `n_failed` per window.
3. `backtest.py`: Kupiec, Christoffersen, Acerbi-Szekely ES test, Basel traffic light.
4. Analysis: interval width over time and with volatility, whether width predicts violations, model-risk-adjusted VaR from the upper bound versus extra capital.

Thesis structure: introduction, theory, simulation study (this repository), empirical study, discussion and limitations.

---

## 7. Reproducing the results

Dependencies: `numpy`, `scipy`, `pandas`, `matplotlib`, `arch` (`TODO:` add `requirements.txt` and the Python version).

```bash
# usage: python run.py <seed> <N> [<N> ...] [--lam L] [--alpha A --beta B --nu V --burn_in K] [--R R] [--B B]

# baseline
python run.py 43 250 500 1000 2500 4000 --R 500 --B 499

# WIG20-like (repeat with seed 44)
python run.py 43 500 1000 2500 --alpha 0.06 --beta 0.93 --nu 8.0 --burn_in 1000 --R 200 --B 199

# S&P 500-like (repeat with seed 44)
python run.py 43 500 1000 2500 --alpha 0.13 --beta 0.86 --nu 6.0 --burn_in 1000 --R 200 --B 199

# skew-t (repeat with seed 44)
python run.py 43 500 1000 2500 --lam -0.4 --R 200 --B 199

# collect raw JSON into one table (pools seeds), then plot
python collect_results.py
python plots.py
```

Each (N, seed, settings) combination writes one file, `results/raw/coverage_results_N{N}_seed{seed}{tag}_R{R}_B{B}.json`. Files from earlier pilot versions (older format, fewer methods) are excluded from the figures.

---

## 8. Repository layout

```
config.py           simulation and experiment parameters (frozen dataclass)
simulate.py         GARCH-t and skew-t simulation, true VaR/ES
estimate.py         GARCH-t fit, conditional variance, VaR/ES from model or residuals
bootstrap.py        parametric, residual and Bayesian bootstrap
coverage.py         coverage / width experiment for one N
run.py              command-line runner, one JSON per N
collect_results.py  raw JSON -> results/wyniki_symulacji.csv (pools seeds)
plots.py            coverage and width figures -> results/figures/
results/raw/        raw JSON results
results/figures/    figures
```

---

## 9. Changes relative to the original plan

- Added the **Bayesian bootstrap** (Dirichlet weights) next to parametric and residual.
- Added the **empirical-quantile mode**, evaluated alongside the theoretical one.
- Added the **N grid** (250-4000) and three extra worlds: WIG20-like, S&P 500-like, skew-t.
- Added Monte Carlo bands to the coverage figure and pooling of seeds.
- The optional asymptotic (delta-method) interval was not implemented.

---

## 10. References

`TODO:` add references (bootstrap for GARCH, filtered historical simulation, interval-forecast and ES backtesting, bootstrap foundations, literature on VaR/ES intervals).