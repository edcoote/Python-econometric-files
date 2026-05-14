"""
01_regression.py
================
Linear regression toolkit: OLS, robust SE, WLS, 2SLS (IV), and panel models.
Adapt by swapping in your DataFrame and variable names.

Dependencies: pandas, numpy, statsmodels, linearmodels
    pip install pandas numpy statsmodels linearmodels
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from linearmodels import PanelOLS, RandomEffects, PooledOLS, BetweenOLS

# ── 0. Load data ─────────────────────────────────────────────────────────────
# Replace with your own data source
df = pd.read_csv("your_data.csv")

# ── 1. OLS ────────────────────────────────────────────────────────────────────
def run_ols(data, outcome, predictors, add_constant=True):
    """
    Standard OLS regression.

    Parameters
    ----------
    data       : pd.DataFrame
    outcome    : str  – dependent variable
    predictors : list – independent variables
    add_constant : bool

    Returns
    -------
    RegressionResultsWrapper
    """
    X = data[predictors].copy()
    if add_constant:
        X = sm.add_constant(X)
    y = data[outcome]
    model = sm.OLS(y, X, missing="drop").fit()
    print(model.summary())
    return model


# ── 2. OLS with robust / clustered standard errors ───────────────────────────
def run_ols_robust(data, outcome, predictors, cov_type="HC3", cluster_var=None):
    """
    OLS with heteroscedasticity-robust or clustered SEs.

    cov_type options:
        'HC1'  – White (small-sample corrected)
        'HC3'  – MacKinnon-White (default, recommended)
        'cluster' – cluster-robust (set cluster_var)
    """
    X = sm.add_constant(data[predictors])
    y = data[outcome]
    model = sm.OLS(y, X, missing="drop").fit()

    if cov_type == "cluster" and cluster_var:
        robust_model = model.get_robustcov_results(
            cov_type="cluster",
            groups=data[cluster_var]
        )
    else:
        robust_model = model.get_robustcov_results(cov_type=cov_type)

    print(robust_model.summary())
    return robust_model


# ── 3. Weighted Least Squares ─────────────────────────────────────────────────
def run_wls(data, outcome, predictors, weights_col):
    """
    WLS: useful when observations have known precision/sampling weights.
    """
    X = sm.add_constant(data[predictors])
    y = data[outcome]
    w = data[weights_col]
    model = sm.WLS(y, X, weights=w, missing="drop").fit()
    print(model.summary())
    return model


# ── 4. Two-Stage Least Squares (IV) ──────────────────────────────────────────
def run_2sls(data, outcome, endog_vars, instruments, exog_vars=None):
    """
    2SLS via statsmodels.

    Parameters
    ----------
    outcome    : str  – dependent variable
    endog_vars : list – endogenous regressors
    instruments: list – excluded instruments
    exog_vars  : list – included exogenous regressors (always instrumented by themselves)
    """
    from statsmodels.sandbox.regression.gmm import IV2SLS

    endog = data[endog_vars[0]]   # IV2SLS takes single endogenous var
    instr = sm.add_constant(data[instruments + (exog_vars or [])])
    exog  = sm.add_constant(data[(exog_vars or []) + endog_vars])

    model = IV2SLS(data[outcome], exog, instrument=instr).fit()
    print(model.summary())
    return model


# ── 5. Panel Data ─────────────────────────────────────────────────────────────
def run_panel(data, outcome, predictors, entity_col, time_col,
              model_type="fe", entity_effects=True, time_effects=False):
    """
    Panel regression via linearmodels.

    model_type : 'fe'     – Fixed Effects (within estimator)
                 're'     – Random Effects (Swamy-Arora)
                 'pooled' – Pooled OLS
                 'be'     – Between Effects

    Requires data indexed as (entity, time).
    """
    panel_data = data.set_index([entity_col, time_col])
    y = panel_data[outcome]
    X = sm.add_constant(panel_data[predictors])

    if model_type == "fe":
        mod = PanelOLS(y, X, entity_effects=entity_effects,
                       time_effects=time_effects)
    elif model_type == "re":
        mod = RandomEffects(y, X)
    elif model_type == "pooled":
        mod = PooledOLS(y, X)
    elif model_type == "be":
        mod = BetweenOLS(y, X)
    else:
        raise ValueError("model_type must be 'fe', 're', 'pooled', or 'be'")

    result = mod.fit(cov_type="clustered", cluster_entity=True)
    print(result.summary)
    return result


# ── 6. Hausman test (FE vs RE) ────────────────────────────────────────────────
def hausman_test(fe_result, re_result):
    """
    Hausman specification test.
    H0: RE is consistent (prefer RE for efficiency).
    Reject H0 → use FE.
    """
    b_fe = fe_result.params
    b_re = re_result.params
    common = b_fe.index.intersection(b_re.index)
    diff = b_fe[common] - b_re[common]

    V_fe = fe_result.cov.loc[common, common]
    V_re = re_result.cov.loc[common, common]
    V_diff = V_fe - V_re

    chi2 = float(diff @ np.linalg.inv(V_diff) @ diff)
    df   = len(common)
    from scipy import stats
    p_val = 1 - stats.chi2.cdf(chi2, df)
    print(f"Hausman stat = {chi2:.4f}, df = {df}, p = {p_val:.4f}")
    print("→ Prefer FE" if p_val < 0.05 else "→ Cannot reject RE")
    return chi2, p_val


# ── 7. Formula API shortcut ───────────────────────────────────────────────────
def run_formula_ols(data, formula):
    """
    Patsy-formula interface, e.g.:
        formula = "cost ~ age + C(sex) + np.log(income)"
    """
    model = smf.ols(formula=formula, data=data, missing="drop").fit()
    print(model.summary())
    return model


# ── EXAMPLE (comment out when adapting) ──────────────────────────────────────
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n   = 500
    demo = pd.DataFrame({
        "y":       rng.normal(0, 1, n),
        "x1":      rng.normal(0, 1, n),
        "x2":      rng.binomial(1, 0.4, n),
        "weight":  rng.uniform(0.5, 2, n),
        "cluster": rng.integers(0, 20, n),
        "entity":  np.repeat(np.arange(50), 10),
        "time":    np.tile(np.arange(10), 50),
    })
    demo["y"] += 0.5 * demo["x1"] + 0.3 * demo["x2"]

    print("\n=== OLS ===")
    run_ols(demo, "y", ["x1", "x2"])

    print("\n=== OLS robust HC3 ===")
    run_ols_robust(demo, "y", ["x1", "x2"])

    print("\n=== OLS clustered SE ===")
    run_ols_robust(demo, "y", ["x1", "x2"], cov_type="cluster", cluster_var="cluster")

    print("\n=== WLS ===")
    run_wls(demo, "y", ["x1", "x2"], weights_col="weight")

    print("\n=== Panel FE ===")
    run_panel(demo, "y", ["x1", "x2"], entity_col="entity", time_col="time", model_type="fe")
