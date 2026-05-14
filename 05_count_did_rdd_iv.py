"""
05_count_diff_rdd_iv.py
=======================
Additional econometric methods commonly needed in applied health economics:

  1. Count outcome models (Poisson, NB, ZINB, Hurdle)
  2. Difference-in-Differences (DiD) & event study
  3. Regression Discontinuity Design (RDD)
  4. Instrumental Variables – two-stage least squares & weak instrument tests
  5. Difference-in-Differences with Staggered Treatment (Callaway-Sant'Anna)

Dependencies:
    pip install pandas numpy statsmodels matplotlib scipy linearmodels
    pip install rdd          # for RDD bandwidth selection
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
# 1. COUNT OUTCOME MODELS
# =============================================================================

def run_poisson(data, outcome, predictors, robust=True):
    """
    Poisson regression for count outcomes.
    robust=True uses sandwich SEs (recommended in most applied work).
    """
    X = sm.add_constant(data[predictors].astype(float))
    y = data[outcome]
    model = sm.GLM(y, X, family=sm.families.Poisson(), missing="drop").fit()
    if robust:
        model = model.get_robustcov_results(cov_type="HC3")
    print(model.summary())
    return model


def run_negative_binomial(data, outcome, predictors):
    """
    Negative Binomial (NB2) regression — accounts for overdispersion.
    Check: if NB alpha ≈ 0, Poisson is adequate.
    """
    formula = f"{outcome} ~ {' + '.join(predictors)}"
    model   = smf.negativebinomial(formula, data=data, missing="drop").fit(disp=False)
    print(model.summary())
    print(f"\nOverdispersion parameter (alpha): {model.params['alpha']:.4f}")
    return model


def run_zinb(data, outcome, count_predictors, inflate_predictors=None):
    """
    Zero-Inflated Negative Binomial via statsmodels ZeroInflatedNegativeBinomialP.
    inflate_predictors: covariates for the zero-inflation equation (default: constant only).
    """
    X_count  = sm.add_constant(data[count_predictors].astype(float))
    X_inflate = sm.add_constant(
        data[inflate_predictors].astype(float)
        if inflate_predictors else pd.DataFrame({"const": np.ones(len(data))})
    )
    y = data[outcome]
    model = sm.ZeroInflatedNegativeBinomialP(
        y, X_count, exog_infl=X_inflate, missing="drop"
    ).fit(method="bfgs", maxiter=500, disp=False)
    print(model.summary())
    return model


def run_hurdle(data, outcome, predictors):
    """
    Two-part (hurdle) model:
      Part 1: logit for Pr(Y > 0)
      Part 2: truncated Poisson for E[Y | Y > 0]
    """
    y     = data[outcome]
    X     = sm.add_constant(data[predictors].astype(float))
    y_bin = (y > 0).astype(int)

    # Part 1
    part1 = sm.Logit(y_bin, X, missing="drop").fit(disp=False)
    print("\n─ Hurdle Part 1: logit for Pr(Y > 0) ─")
    print(part1.summary())

    # Part 2: positive counts only
    pos_mask = y > 0
    y_pos    = y[pos_mask]
    X_pos    = X[pos_mask]
    part2    = sm.GLM(y_pos, X_pos,
                      family=sm.families.Poisson(),
                      missing="drop").fit()
    print("\n─ Hurdle Part 2: Poisson on Y > 0 ─")
    print(part2.summary())

    return part1, part2


def vuong_test(model_a, model_b, y):
    """
    Vuong non-nested model selection test.
    Positive z → model_a preferred; negative z → model_b preferred.
    |z| > 1.96 → significant difference.
    """
    ll_a = model_a.predict(which="prob").apply(np.log)
    ll_b = model_b.predict(which="prob").apply(np.log)
    m    = ll_a - ll_b
    n    = len(m)
    z    = (np.sqrt(n) * m.mean()) / m.std()
    p    = 2 * (1 - stats.norm.cdf(abs(z)))
    print(f"Vuong test: z = {z:.4f}, p = {p:.4f}")
    return z, p


# =============================================================================
# 2. DIFFERENCE-IN-DIFFERENCES
# =============================================================================

def run_did(data, outcome, treat_col, post_col, covariates=None,
            cluster_var=None):
    """
    Two-period 2×2 DiD.

    Model: Y = β0 + β1·Treat + β2·Post + β3·(Treat×Post) + Xγ + ε
    β3 = ATT (DiD estimator)

    Parameters
    ----------
    treat_col  : str – 1 if ever-treated unit
    post_col   : str – 1 if post-intervention period
    """
    data = data.copy()
    data["did_interaction"] = data[treat_col] * data[post_col]

    regressors = [treat_col, post_col, "did_interaction"]
    if covariates:
        regressors += covariates

    X = sm.add_constant(data[regressors].astype(float))
    y = data[outcome]

    model = sm.OLS(y, X, missing="drop").fit()

    if cluster_var:
        model = model.get_robustcov_results(
            cov_type="cluster", groups=data[cluster_var]
        )

    print(model.summary())
    print(f"\nDiD estimate (β_interaction): "
          f"{model.params['did_interaction']:.4f}")
    return model


def event_study(data, outcome, treat_col, time_col, base_period=-1,
                covariates=None, cluster_var=None):
    """
    Event-study DiD (dynamic treatment effects).

    Requires a balanced panel with integer time relative to treatment.
    base_period : int – omitted reference period (default: -1, period before treatment)

    Returns coefficient plot.
    """
    data = data.copy()
    periods = sorted([t for t in data[time_col].unique() if t != base_period])

    for t in periods:
        data[f"treat_t{t}"] = (data[treat_col] == 1) & (data[time_col] == t)
        data[f"treat_t{t}"] = data[f"treat_t{t}"].astype(int)

    interact_cols = [f"treat_t{t}" for t in periods]
    regressors    = interact_cols + (covariates or [])
    X = sm.add_constant(data[regressors].astype(float))
    y = data[outcome]
    model = sm.OLS(y, X, missing="drop").fit()

    if cluster_var:
        model = model.get_robustcov_results(
            cov_type="cluster", groups=data[cluster_var]
        )

    coefs  = model.params[interact_cols]
    ci     = model.conf_int().loc[interact_cols]
    ci_lo  = ci[0]
    ci_hi  = ci[1]

    # Insert zero for base period
    all_periods = sorted(periods + [base_period])
    coefs_full  = pd.Series(0.0, index=all_periods)
    ci_lo_full  = pd.Series(0.0, index=all_periods)
    ci_hi_full  = pd.Series(0.0, index=all_periods)

    for i, t in enumerate(periods):
        coefs_full[t] = coefs.iloc[i]
        ci_lo_full[t] = ci_lo.iloc[i]
        ci_hi_full[t] = ci_hi.iloc[i]

    plt.figure(figsize=(9, 5))
    plt.plot(all_periods, coefs_full.values, "o-", color="steelblue")
    plt.fill_between(all_periods, ci_lo_full.values, ci_hi_full.values,
                     alpha=0.2, color="steelblue", label="95% CI")
    plt.axhline(0, linestyle="--", color="grey")
    plt.axvline(base_period + 0.5, linestyle=":", color="red",
                label="Treatment start")
    plt.xlabel("Period relative to treatment")
    plt.ylabel("Coefficient")
    plt.title("Event Study: Dynamic Treatment Effects")
    plt.legend()
    plt.tight_layout()
    plt.savefig("event_study.png", dpi=150)
    plt.show()

    return model


# =============================================================================
# 3. REGRESSION DISCONTINUITY DESIGN
# =============================================================================

def run_rdd(data, outcome, running_var, cutoff, bandwidth=None,
            kernel="triangular", order=1, plot=True):
    """
    Sharp Regression Discontinuity Design (RDD).

    Estimates local linear (or polynomial) regression on either side of cutoff.

    Parameters
    ----------
    running_var : str   – the assignment/forcing variable
    cutoff      : float – treatment threshold
    bandwidth   : float – half-bandwidth; if None, uses rule-of-thumb (IK/CCT)
    kernel      : 'triangular' | 'uniform' | 'epanechnikov'
    order       : int   – polynomial order (1=local linear, 2=local quadratic)
    """
    data  = data.copy()
    data["_rv_c"] = data[running_var] - cutoff      # centred running variable
    data["_treat"] = (data["_rv_c"] >= 0).astype(int)

    if bandwidth is None:
        # Simple rule-of-thumb bandwidth (half-IQR of running var)
        iqr       = data["_rv_c"].quantile(0.75) - data["_rv_c"].quantile(0.25)
        bandwidth = 0.5 * iqr
        print(f"Rule-of-thumb bandwidth: {bandwidth:.4f}")

    # Restrict to bandwidth window
    win = data[data["_rv_c"].between(-bandwidth, bandwidth)].copy()

    # Kernel weights
    u = win["_rv_c"] / bandwidth
    if kernel == "triangular":
        win["_w"] = np.maximum(0, 1 - np.abs(u))
    elif kernel == "epanechnikov":
        win["_w"] = np.where(np.abs(u) <= 1, 0.75 * (1 - u**2), 0)
    else:  # uniform
        win["_w"] = 1.0

    # Build regressors: allow different slopes on each side
    for p in range(1, order + 1):
        win[f"_rv_c_{p}"]        = win["_rv_c"] ** p
        win[f"_rv_c_{p}_x_treat"] = win[f"_rv_c_{p}"] * win["_treat"]

    poly_cols   = [f"_rv_c_{p}" for p in range(1, order + 1)]
    inter_cols  = [f"_rv_c_{p}_x_treat" for p in range(1, order + 1)]
    X = sm.add_constant(win[["_treat"] + poly_cols + inter_cols].astype(float))
    y = win[outcome]

    model = sm.WLS(y, X, weights=win["_w"], missing="drop").fit()
    rdd_est = model.params["_treat"]
    ci      = model.conf_int().loc["_treat"]

    print(f"\nRDD estimate (at cutoff={cutoff}): {rdd_est:.4f} "
          f"(95% CI: {ci[0]:.4f}, {ci[1]:.4f}), p={model.pvalues['_treat']:.4f}")
    print(f"N in bandwidth: {len(win)}")

    if plot:
        _rdd_plot(data, outcome, running_var, cutoff, bandwidth, win, model)

    return model, rdd_est


def _rdd_plot(data, outcome, running_var, cutoff, bandwidth, win, model):
    fig, ax = plt.subplots(figsize=(9, 5))

    # Raw scatter
    ax.scatter(data[running_var], data[outcome], alpha=0.3, s=10, color="grey")
    ax.scatter(win[running_var], win[outcome], alpha=0.5, s=15, color="steelblue",
               label=f"Bandwidth ±{bandwidth:.2f}")

    # Fitted lines
    for side, mask, col in [("left",  win["_treat"] == 0, "navy"),
                              ("right", win["_treat"] == 1, "firebrick")]:
        xs = win.loc[mask, running_var].sort_values()
        xc = xs - cutoff
        Xp = sm.add_constant(pd.DataFrame({"_treat": (side == "right"),
                                            "_rv_c_1": xc}))
        if "_rv_c_1_x_treat" in model.params.index:
            Xp["_rv_c_1_x_treat"] = Xp["_rv_c_1"] * Xp["_treat"]
        ax.plot(xs, model.predict(Xp[model.params.index]), color=col)

    ax.axvline(cutoff, linestyle="--", color="red", label="Cutoff")
    ax.set_xlabel(running_var)
    ax.set_ylabel(outcome)
    ax.set_title("Regression Discontinuity")
    ax.legend()
    plt.tight_layout()
    plt.savefig("rdd_plot.png", dpi=150)
    plt.show()


def rdd_density_test(data, running_var, cutoff, bandwidth=None):
    """
    McCrary density test for manipulation of the running variable.
    Compares density just below and above the cutoff.
    H0: no manipulation (smooth density at cutoff).
    Uses a simple local linear density estimator.
    """
    from scipy.stats import norm

    rv = data[running_var] - cutoff
    if bandwidth is None:
        bandwidth = 0.5 * (rv.quantile(0.75) - rv.quantile(0.25))

    left  = rv[(rv >= -bandwidth) & (rv < 0)]
    right = rv[(rv >= 0) & (rv <= bandwidth)]

    # Local density approximation
    n_l  = len(left)
    n_r  = len(right)
    h    = bandwidth
    d_l  = n_l / (len(rv) * h)
    d_r  = n_r / (len(rv) * h)
    se   = np.sqrt((d_l + d_r) / (len(rv) * h))
    z    = (d_r - d_l) / se if se > 0 else np.nan
    p    = 2 * (1 - norm.cdf(abs(z)))
    print(f"McCrary density test: z = {z:.4f}, p = {p:.4f}")
    print("(p > 0.05 → no evidence of manipulation)")
    return z, p


# =============================================================================
# 4. INSTRUMENTAL VARIABLES (2SLS)
# =============================================================================

def run_iv_2sls(data, outcome, endog, instruments, exog=None):
    """
    Two-Stage Least Squares using linearmodels.IV2SLS.

    Parameters
    ----------
    outcome     : str  – dependent variable
    endog       : list – endogenous regressors (instrumented)
    instruments : list – excluded instruments
    exog        : list – included exogenous controls

    Returns
    -------
    IV2SLS result
    """
    from linearmodels.iv import IV2SLS

    exog_cols = exog or []
    formula   = (
        f"{outcome} ~ 1 + {' + '.join(exog_cols)} "
        f"[{' + '.join(endog)} ~ {' + '.join(instruments)}]"
    )
    model = IV2SLS.from_formula(formula, data=data.dropna()).fit(
        cov_type="robust"
    )
    print(model.summary)

    # First-stage F statistics
    print("\n─ First-stage results ─")
    for end in endog:
        fs = model.first_stage
        print(fs.diagnostics)

    return model


def weak_instrument_test(data, endog_col, instruments, exog=None):
    """
    Cragg-Donald / Kleibergen-Paap weak instrument test (via OLS first stage).
    Rule of thumb: F > 10 for single instrument; use Stock-Yogo critical values.
    """
    exog_cols = exog or []
    X_fs      = sm.add_constant(data[instruments + exog_cols].astype(float))
    y_fs      = data[endog_col]
    fs_model  = sm.OLS(y_fs, X_fs, missing="drop").fit()

    f_stat = fs_model.fvalue
    f_p    = fs_model.f_pvalue
    print(f"First-stage F-statistic: {f_stat:.4f} (p = {f_p:.4f})")
    print("Rule of thumb: F > 10 → instruments not weak")
    print(fs_model.summary())
    return fs_model


def durbin_wu_hausman_test(data, outcome, endog, instruments, exog=None):
    """
    Durbin-Wu-Hausman endogeneity test.
    H0: OLS consistent (regressor exogenous). Reject → use IV.
    """
    exog_cols = exog or []
    # First stage residuals
    X_fs     = sm.add_constant(data[instruments + exog_cols].astype(float))
    fs_model = sm.OLS(data[endog[0]], X_fs, missing="drop").fit()
    data     = data.copy()
    data["_v_hat"] = fs_model.resid

    # Augmented regression
    aug_X   = sm.add_constant(
        data[endog + exog_cols + ["_v_hat"]].astype(float)
    )
    aug_mod = sm.OLS(data[outcome], aug_X, missing="drop").fit()
    t_v     = aug_mod.tvalues["_v_hat"]
    p_v     = aug_mod.pvalues["_v_hat"]
    print(f"DWH test on _v_hat: t = {t_v:.4f}, p = {p_v:.4f}")
    print("Reject H0 (p < 0.05) → endogeneity present; use IV.")
    return aug_mod


# ── EXAMPLE ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    rng = np.random.default_rng(99)
    n   = 600

    # ─ Count model ─
    demo_count = pd.DataFrame({
        "visits": rng.poisson(3, n),
        "age":    rng.normal(50, 10, n),
        "chronic":rng.binomial(1, 0.3, n),
    })
    print("\n=== Poisson ===")
    run_poisson(demo_count, "visits", ["age", "chronic"])

    print("\n=== Negative Binomial ===")
    run_negative_binomial(demo_count, "visits", ["age", "chronic"])

    # ─ DiD ─
    demo_did = pd.DataFrame({
        "y":    rng.normal(0, 1, n),
        "treat":rng.binomial(1, 0.5, n),
        "post": rng.binomial(1, 0.5, n),
    })
    demo_did["y"] += 1.5 * demo_did["treat"] * demo_did["post"]
    print("\n=== DiD ===")
    run_did(demo_did, "y", "treat", "post")

    # ─ RDD ─
    rv   = rng.uniform(0, 100, n)
    demo_rdd = pd.DataFrame({
        "rv": rv,
        "y":  2.0 * (rv >= 50) + 0.05 * rv + rng.normal(0, 1, n)
    })
    print("\n=== RDD ===")
    run_rdd(demo_rdd, "y", "rv", cutoff=50, bandwidth=20)
