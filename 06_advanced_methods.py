"""
06_advanced_methods.py
======================
Advanced applied econometric methods:

  1. Mediation analysis (Baron-Kenny + bootstrapped indirect effects)
  2. Quantile regression (full distributional effects)
  3. Linear mixed-effects models (multi-level / random-effects)
  4. Generalised Estimating Equations (GEE, clustered/longitudinal)
  5. Meta-regression (WLS-based, for systematic review work)
  6. Inverse Probability Weighting (IPW/IPTW) — alternative to matching
  7. Interrupted Time Series (ITS) — pre-post intervention in time series

Dependencies:
    pip install pandas numpy statsmodels scipy matplotlib
    pip install pymc              # for Bayesian mediation (optional)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from scipy import stats


# ── 0. Load data ─────────────────────────────────────────────────────────────
df = pd.read_csv("your_data.csv")


# =============================================================================
# 1. MEDIATION ANALYSIS
# =============================================================================

def mediation_analysis(data, outcome, treatment, mediator, covariates=None,
                       n_boot=1000, seed=42):
    """
    Baron-Kenny mediation + Sobel test + bootstrapped 95% CI for indirect effect.

    Returns
    -------
    dict with 'total', 'direct' (c'), 'indirect' (a×b), 'proportion_mediated'
    """
    rng   = np.random.default_rng(seed)
    covs  = covariates or []

    def _fit(formula_, d):
        return smf.ols(formula_, data=d, missing="drop").fit()

    # Step 1 – total effect: Y ~ T + X
    f1     = f"{outcome} ~ {treatment} + {' + '.join(covs)}" if covs else f"{outcome} ~ {treatment}"
    mod_c  = _fit(f1, data)
    c_total = mod_c.params[treatment]

    # Step 2 – mediator model: M ~ T + X
    f2    = f"{mediator} ~ {treatment} + {' + '.join(covs)}" if covs else f"{mediator} ~ {treatment}"
    mod_a = _fit(f2, data)
    a     = mod_a.params[treatment]

    # Step 3 – outcome model with mediator: Y ~ T + M + X
    f3    = (f"{outcome} ~ {treatment} + {mediator} + {' + '.join(covs)}"
             if covs else f"{outcome} ~ {treatment} + {mediator}")
    mod_b = _fit(f3, data)
    b     = mod_b.params[mediator]
    c_prime = mod_b.params[treatment]

    # Indirect effect
    indirect = a * b

    # Sobel test
    se_a     = mod_a.bse[treatment]
    se_b     = mod_b.bse[mediator]
    sobel_se = np.sqrt(b**2 * se_a**2 + a**2 * se_b**2)
    sobel_z  = indirect / sobel_se
    sobel_p  = 2 * (1 - stats.norm.cdf(abs(sobel_z)))

    # Bootstrapped CI
    indirect_boot = []
    n = len(data.dropna(subset=[outcome, treatment, mediator] + covs))
    df_clean = data[[outcome, treatment, mediator] + covs].dropna()
    for _ in range(n_boot):
        samp = df_clean.sample(n=n, replace=True, random_state=rng.integers(1e6))
        try:
            a_b  = smf.ols(f2, data=samp).fit().params[treatment]
            b_b  = smf.ols(f3, data=samp).fit().params[mediator]
            indirect_boot.append(a_b * b_b)
        except Exception:
            continue

    ci_lo, ci_hi = np.percentile(indirect_boot, [2.5, 97.5])
    prop_med     = indirect / c_total if c_total != 0 else np.nan

    print("\n─ Mediation Analysis ─")
    print(f"  Total effect   (c):  {c_total:.4f}")
    print(f"  Direct effect  (c'): {c_prime:.4f}")
    print(f"  Indirect (a×b):      {indirect:.4f}")
    print(f"  Sobel z = {sobel_z:.4f}, p = {sobel_p:.4f}")
    print(f"  Bootstrap 95% CI:    [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"  Proportion mediated: {prop_med:.3f}")

    return {
        "total": c_total, "direct": c_prime,
        "indirect": indirect, "proportion_mediated": prop_med,
        "boot_ci": (ci_lo, ci_hi), "sobel_p": sobel_p,
    }


# =============================================================================
# 2. QUANTILE REGRESSION
# =============================================================================

def run_quantile_regression(data, outcome, predictors,
                              quantiles=None, plot_coef=None):
    """
    Quantile regression across multiple quantiles.

    Parameters
    ----------
    quantiles  : list – e.g. [0.1, 0.25, 0.5, 0.75, 0.9]
    plot_coef  : str  – predictor name to plot coefficient across quantiles

    Returns
    -------
    dict {quantile: result}
    """
    if quantiles is None:
        quantiles = [0.10, 0.25, 0.50, 0.75, 0.90]

    formula = f"{outcome} ~ {' + '.join(predictors)}"
    results = {}

    for q in quantiles:
        mod = smf.quantreg(formula, data=data, missing="drop").fit(q=q)
        results[q] = mod
        ci  = mod.conf_int()
        coef = mod.params
        print(f"\nQuantile {q:.2f}:")
        for c in predictors:
            print(f"  {c}: {coef[c]:.4f} ({ci.loc[c, 0]:.4f}, {ci.loc[c, 1]:.4f})")

    if plot_coef:
        coefs  = [results[q].params[plot_coef] for q in quantiles]
        ci_lo  = [results[q].conf_int().loc[plot_coef, 0] for q in quantiles]
        ci_hi  = [results[q].conf_int().loc[plot_coef, 1] for q in quantiles]

        # OLS comparison
        ols    = smf.ols(formula, data=data).fit()
        ols_c  = ols.params[plot_coef]
        ols_ci = ols.conf_int().loc[plot_coef]

        plt.figure(figsize=(8, 5))
        plt.plot(quantiles, coefs, "o-", label=f"Quantile reg ({plot_coef})")
        plt.fill_between(quantiles, ci_lo, ci_hi, alpha=0.2)
        plt.axhline(ols_c, linestyle="--", color="red", label="OLS")
        plt.axhspan(ols_ci[0], ols_ci[1], alpha=0.1, color="red")
        plt.xlabel("Quantile")
        plt.ylabel("Coefficient")
        plt.title(f"Quantile regression coefficients: {plot_coef}")
        plt.legend()
        plt.tight_layout()
        plt.savefig("quantile_regression.png", dpi=150)
        plt.show()

    return results


# =============================================================================
# 3. MIXED-EFFECTS MODELS (MLM)
# =============================================================================

def run_mixed_effects(data, outcome, fixed_effects, random_effect_group,
                      random_slopes=None, reml=True):
    """
    Linear mixed-effects model via statsmodels MixedLM.

    Parameters
    ----------
    fixed_effects       : list – fixed-effect predictors
    random_effect_group : str  – grouping variable (level-2 unit)
    random_slopes       : list – variables with random slopes (subset of fixed_effects)
    reml                : bool – restricted ML estimation (default True)

    Example
    -------
    run_mixed_effects(df, "pain_score",
                      fixed_effects=["time", "treatment", "age"],
                      random_effect_group="patient_id",
                      random_slopes=["time"])
    """
    formula = f"{outcome} ~ {' + '.join(fixed_effects)}"

    if random_slopes:
        re_formula = "~ " + " + ".join(random_slopes)
    else:
        re_formula = None

    model = smf.mixedlm(
        formula=formula,
        data=data.dropna(),
        groups=data[random_effect_group],
        re_formula=re_formula,
    ).fit(reml=reml)

    print(model.summary())
    icc = _compute_icc(model)
    print(f"\nIntraclass Correlation Coefficient (ICC): {icc:.4f}")
    return model


def _compute_icc(model):
    """ICC = var(random) / [var(random) + var(residual)]"""
    try:
        var_re  = float(model.cov_re.iloc[0, 0])
        var_res = model.scale
        return var_re / (var_re + var_res)
    except Exception:
        return np.nan


# =============================================================================
# 4. GENERALISED ESTIMATING EQUATIONS (GEE)
# =============================================================================

def run_gee(data, outcome, predictors, group_col, time_col=None,
            family="gaussian", cov_struct="exchangeable"):
    """
    GEE for clustered/longitudinal data — estimates population-average effects.

    family     : 'gaussian' | 'binomial' | 'poisson'
    cov_struct : 'independence' | 'exchangeable' | 'unstructured' | 'ar1'

    GEE vs MLM: GEE gives marginal (population-average) effects; MLM gives
    conditional (subject-specific) effects. GEE preferred when marginal
    interpretation is desired (e.g. public health interventions).
    """
    import statsmodels.genmod.cov_struct as cov_structs

    family_map = {
        "gaussian": sm.families.Gaussian(),
        "binomial": sm.families.Binomial(),
        "poisson":  sm.families.Poisson(),
    }
    cov_map = {
        "independence":   cov_structs.Independence(),
        "exchangeable":   cov_structs.Exchangeable(),
        "unstructured":   cov_structs.Unstructured(),
        "ar1":            cov_structs.Autoregressive(),
    }

    formula = f"{outcome} ~ {' + '.join(predictors)}"
    model = smf.gee(
        formula=formula,
        groups=data[group_col],
        data=data.dropna(),
        family=family_map[family],
        cov_struct=cov_map[cov_struct],
        time=data[time_col] if time_col else None,
    ).fit()

    print(model.summary())
    return model


# =============================================================================
# 5. META-REGRESSION
# =============================================================================

def run_meta_regression(effect_sizes, variances, moderators=None,
                         method="DL"):
    """
    Meta-regression (WLS-based random-effects model).

    Parameters
    ----------
    effect_sizes : array-like – e.g. log-ORs or SMDs
    variances    : array-like – within-study variances (SE²)
    moderators   : pd.DataFrame – study-level moderator variables
    method       : 'DL' (DerSimonian-Laird τ²) | 'fixed'

    Returns
    -------
    dict with τ², I², pooled effect
    """
    es  = np.array(effect_sizes)
    var = np.array(variances)
    k   = len(es)

    # DerSimonian-Laird tau²
    w_fixed = 1 / var
    theta_fixed = np.sum(w_fixed * es) / np.sum(w_fixed)
    Q = np.sum(w_fixed * (es - theta_fixed)**2)
    df_Q = k - 1
    Q_p  = 1 - stats.chi2.cdf(Q, df_Q)
    C    = np.sum(w_fixed) - np.sum(w_fixed**2) / np.sum(w_fixed)
    tau2 = max(0, (Q - df_Q) / C) if method == "DL" else 0
    I2   = max(0, (Q - df_Q) / Q) * 100

    print(f"\n─ Heterogeneity ─")
    print(f"  Q = {Q:.4f}, df = {df_Q}, p = {Q_p:.4f}")
    print(f"  τ² = {tau2:.6f}")
    print(f"  I² = {I2:.1f}%")

    # Random-effects weights
    w_re     = 1 / (var + tau2)
    theta_re = np.sum(w_re * es) / np.sum(w_re)
    se_re    = np.sqrt(1 / np.sum(w_re))
    ci_lo    = theta_re - 1.96 * se_re
    ci_hi    = theta_re + 1.96 * se_re

    print(f"\n─ Pooled effect (RE) ─")
    print(f"  θ = {theta_re:.4f} (95% CI: [{ci_lo:.4f}, {ci_hi:.4f}])")

    # Meta-regression
    if moderators is not None:
        X = sm.add_constant(moderators.astype(float))
        mr_model = sm.WLS(es, X, weights=w_re).fit()
        print("\n─ Meta-regression ─")
        print(mr_model.summary())
        return mr_model

    return {"theta_re": theta_re, "ci": (ci_lo, ci_hi),
            "tau2": tau2, "I2": I2, "Q": Q, "Q_p": Q_p}


# =============================================================================
# 6. INVERSE PROBABILITY WEIGHTING (IPW / IPTW)
# =============================================================================

def run_ipw(data, outcome, treatment_col, covariates,
            stabilised=True, trim_percentile=1.0):
    """
    Inverse Probability (of Treatment) Weighting for ATT/ATE.

    stabilised : bool  – use stabilised weights (σ(T)/σ(T|X))
    trim_percentile : float – trim extreme weights at this percentile (each tail)
    """
    from sklearn.linear_model import LogisticRegression

    X = data[covariates].astype(float)
    T = data[treatment_col]

    lr = LogisticRegression(max_iter=1000, solver="lbfgs")
    lr.fit(X, T)
    ps = lr.predict_proba(X)[:, 1]

    data = data.copy()
    data["pscore"] = ps

    # Unstabilised weights
    data["ipw"] = np.where(T == 1, 1 / ps, 1 / (1 - ps))

    if stabilised:
        p_t = T.mean()
        data["ipw"] = np.where(T == 1, p_t / ps, (1 - p_t) / (1 - ps))

    # Trim extreme weights
    lo, hi = np.percentile(data["ipw"], [trim_percentile, 100 - trim_percentile])
    data["ipw"] = data["ipw"].clip(lo, hi)

    print(f"IPW weight summary:\n{data['ipw'].describe().round(4)}")

    # Weighted outcome model
    X_out = sm.add_constant(data[[treatment_col]].astype(float))
    model = sm.WLS(data[outcome], X_out, weights=data["ipw"],
                   missing="drop").fit(cov_type="HC3")
    ate   = model.params[treatment_col]
    ci    = model.conf_int().loc[treatment_col]
    print(f"\nIPW ATE: {ate:.4f} (95% CI: [{ci[0]:.4f}, {ci[1]:.4f}])")
    return data, model


# =============================================================================
# 7. INTERRUPTED TIME SERIES (ITS)
# =============================================================================

def run_its(data, outcome, time_col, intervention_time,
            covariates=None, plot=True):
    """
    Interrupted Time Series analysis (segmented regression).

    Model: Y = β0 + β1·T + β2·X + β3·(T − T_int)·X + ε
      T     = time trend
      X     = intervention indicator (1 after)
      β2    = immediate level change
      β3    = change in slope (trend) after intervention
    """
    data = data.copy().sort_values(time_col).reset_index(drop=True)
    data["_T"]       = data[time_col]
    data["_X"]       = (data[time_col] >= intervention_time).astype(int)
    data["_T_after"] = (data[time_col] - intervention_time) * data["_X"]

    regressors = ["_T", "_X", "_T_after"] + (covariates or [])
    X = sm.add_constant(data[regressors].astype(float))
    y = data[outcome]

    model = sm.OLS(y, X, missing="drop").fit(cov_type="HAC",
                                              cov_kwds={"maxlags": 3})
    print(model.summary())

    level_change = model.params["_X"]
    slope_change = model.params["_T_after"]
    print(f"\nImmediate level change: {level_change:.4f} "
          f"(p={model.pvalues['_X']:.4f})")
    print(f"Slope change:           {slope_change:.4f} "
          f"(p={model.pvalues['_T_after']:.4f})")

    if plot:
        plt.figure(figsize=(10, 5))
        plt.scatter(data[time_col], data[outcome], s=20, color="grey", alpha=0.6)
        plt.plot(data[time_col], model.fittedvalues, color="steelblue", lw=2)
        plt.axvline(intervention_time, linestyle="--", color="red",
                    label=f"Intervention (t={intervention_time})")
        plt.xlabel("Time")
        plt.ylabel(outcome)
        plt.title("Interrupted Time Series")
        plt.legend()
        plt.tight_layout()
        plt.savefig("its.png", dpi=150)
        plt.show()

    return model


# ── EXAMPLE ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    rng = np.random.default_rng(5)
    n   = 500

    demo = pd.DataFrame({
        "x":        rng.normal(0, 1, n),
        "mediator": rng.normal(0, 1, n),
        "y":        rng.normal(0, 1, n),
        "group":    rng.integers(0, 20, n),
    })
    demo["mediator"] += 0.5 * demo["x"]
    demo["y"]        += 0.3 * demo["mediator"] + 0.4 * demo["x"]

    print("\n=== MEDIATION ===")
    mediation_analysis(demo, "y", "x", "mediator", n_boot=500)

    print("\n=== QUANTILE REGRESSION ===")
    run_quantile_regression(demo, "y", ["x"], plot_coef="x")

    print("\n=== GEE ===")
    run_gee(demo, "y", ["x"], group_col="group", family="gaussian")

    # ITS
    T  = np.arange(1, 61)
    y  = 50 + 0.5 * T + np.where(T >= 30, 5, 0) + rng.normal(0, 2, 60)
    ts = pd.DataFrame({"t": T, "y": y})
    print("\n=== ITS ===")
    run_its(ts, "y", "t", intervention_time=30)
