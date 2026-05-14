"""
02_binary_outcome_models.py
===========================
Binary outcome models: Logit, Probit, Complementary Log-Log (cloglog),
marginal effects, goodness-of-fit, and ROC/AUC.

Dependencies: pandas, numpy, statsmodels, scikit-learn, matplotlib
    pip install pandas numpy statsmodels scikit-learn matplotlib
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# ── 0. Load data ─────────────────────────────────────────────────────────────
df = pd.read_csv("your_data.csv")


# ── 1. Core binary model function ────────────────────────────────────────────
def run_binary_model(data, outcome, predictors, family="logit",
                     robust=False, cluster_var=None):
    """
    Fit a binary GLM model.

    Parameters
    ----------
    family      : 'logit' | 'probit' | 'cloglog'
    robust      : bool – use heteroscedasticity-robust SEs
    cluster_var : str  – variable name for clustered SEs (overrides robust)

    Returns
    -------
    result object
    """
    family_map = {
        "logit":  sm.families.Binomial(link=sm.families.links.Logit()),
        "probit": sm.families.Binomial(link=sm.families.links.Probit()),
        "cloglog":sm.families.Binomial(link=sm.families.links.CLogLog()),
    }
    if family not in family_map:
        raise ValueError(f"family must be one of {list(family_map)}")

    X = sm.add_constant(data[predictors].astype(float))
    y = data[outcome].astype(float)
    model = sm.GLM(y, X, family=family_map[family], missing="drop").fit()

    if cluster_var:
        model = model.get_robustcov_results(
            cov_type="cluster", groups=data[cluster_var]
        )
    elif robust:
        model = model.get_robustcov_results(cov_type="HC3")

    print(f"\n{'='*60}")
    print(f"  {family.upper()} MODEL  |  outcome: {outcome}")
    print('='*60)
    print(model.summary())
    return model


# ── 2. Marginal effects ───────────────────────────────────────────────────────
def marginal_effects(model, data, predictors, at="mean", family="logit"):
    """
    Compute Average Marginal Effects (AME) or Marginal Effects at the Mean (MEM).

    at : 'mean'    – evaluate at covariate means (MEM)
         'overall' – average over all observations (AME, preferred)

    Note: statsmodels get_margeff() works on Logit/Probit (discrete models),
          not GLM. Re-fit using Logit/Probit discrete classes for this function.
    """
    X = sm.add_constant(data[predictors].astype(float))
    y = data[outcome_col].astype(float) if hasattr(data, outcome_col) else None

    if family == "logit":
        discrete_model = sm.Logit(data["_y_placeholder_"], X, missing="drop")
    else:
        discrete_model = sm.Probit(data["_y_placeholder_"], X, missing="drop")

    print("Use the formula-API wrapper below for marginal effects.")


def marginal_effects_formula(data, formula, family="logit", at="overall"):
    """
    Marginal effects via Patsy formula.

    Example formula: "disease ~ age + C(sex) + bmi"
    at options     : 'overall' (AME), 'mean' (MEM)
    """
    if family == "logit":
        model = smf.logit(formula, data=data, missing="drop").fit(disp=False)
    else:
        model = smf.probit(formula, data=data, missing="drop").fit(disp=False)

    mfx = model.get_margeff(at=at)
    print(mfx.summary())
    return mfx


# ── 3. Goodness-of-fit ────────────────────────────────────────────────────────
def binary_gof(model, y_true, X, threshold=0.5):
    """
    Pseudo-R², Hosmer-Lemeshow test, classification table, and AUC.
    """
    from scipy.stats import chi2

    y_pred_prob = model.predict(X)
    y_pred_class = (y_pred_prob >= threshold).astype(int)
    y_true = np.array(y_true)

    # Pseudo R²
    ll_full = model.llf
    ll_null = model.llnull
    mcf_r2  = 1 - (ll_full / ll_null)
    print(f"McFadden Pseudo-R²  : {mcf_r2:.4f}")
    print(f"Log-likelihood      : {ll_full:.4f}")
    print(f"AIC                 : {model.aic:.4f}")
    print(f"BIC                 : {model.bic:.4f}")

    # Classification table
    tp = np.sum((y_pred_class == 1) & (y_true == 1))
    tn = np.sum((y_pred_class == 0) & (y_true == 0))
    fp = np.sum((y_pred_class == 1) & (y_true == 0))
    fn = np.sum((y_pred_class == 0) & (y_true == 1))
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    print(f"\nClassification (threshold={threshold}):")
    print(f"  Sensitivity : {sensitivity:.3f}")
    print(f"  Specificity : {specificity:.3f}")
    print(f"  Accuracy    : {(tp+tn)/len(y_true):.3f}")

    # Hosmer-Lemeshow
    n_groups = 10
    order    = np.argsort(y_pred_prob)
    groups   = np.array_split(order, n_groups)
    hl_stat  = 0
    for g in groups:
        obs_e = y_true[g].sum()
        exp_e = y_pred_prob[g].sum()
        obs_ne= len(g) - obs_e
        exp_ne= len(g) - exp_e
        if exp_e > 0:
            hl_stat += (obs_e - exp_e)**2 / exp_e
        if exp_ne > 0:
            hl_stat += (obs_ne - exp_ne)**2 / exp_ne
    p_hl = 1 - chi2.cdf(hl_stat, df=n_groups - 2)
    print(f"\nHosmer-Lemeshow: stat={hl_stat:.4f}, p={p_hl:.4f}")
    print("  (p > 0.05 → no evidence of poor fit)")

    # ROC / AUC
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc     = auc(fpr, tpr)
    print(f"\nAUC (c-statistic): {roc_auc:.4f}")

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("1 – Specificity (FPR)")
    plt.ylabel("Sensitivity (TPR)")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=150)
    plt.show()
    return roc_auc


# ── 4. Ordered logit / probit (ordinal outcome) ───────────────────────────────
def run_ordered_logit(data, outcome, predictors):
    """
    Proportional-odds ordered logit for ordinal outcomes (e.g. 0/1/2/3).
    """
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    X = data[predictors].astype(float)
    y = pd.Categorical(data[outcome])

    mod    = OrderedModel(y, X, distr="logit")
    result = mod.fit(method="bfgs", disp=False)
    print(result.summary())
    return result


def run_ordered_probit(data, outcome, predictors):
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    X = data[predictors].astype(float)
    y = pd.Categorical(data[outcome])

    mod    = OrderedModel(y, X, distr="probit")
    result = mod.fit(method="bfgs", disp=False)
    print(result.summary())
    return result


# ── 5. Multinomial logit ──────────────────────────────────────────────────────
def run_multinomial_logit(data, outcome, predictors):
    """
    Multinomial logistic regression for unordered categorical outcomes.
    Base category = first observed level.
    """
    model = smf.mnlogit(
        formula=f"{outcome} ~ {' + '.join(predictors)}",
        data=data,
        missing="drop"
    ).fit(maxiter=200)
    print(model.summary())
    return model


# ── EXAMPLE ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n   = 800
    demo = pd.DataFrame({
        "x1": rng.normal(0, 1, n),
        "x2": rng.normal(0, 1, n),
        "x3": rng.binomial(1, 0.3, n),
    })
    lp = 0.5 * demo["x1"] - 0.4 * demo["x2"] + 0.8 * demo["x3"]
    demo["y"] = rng.binomial(1, 1 / (1 + np.exp(-lp)), n)

    print("\n=== LOGIT ===")
    logit_res = run_binary_model(demo, "y", ["x1", "x2", "x3"], family="logit")

    print("\n=== PROBIT ===")
    probit_res = run_binary_model(demo, "y", ["x1", "x2", "x3"], family="probit")

    print("\n=== MARGINAL EFFECTS (AME) ===")
    marginal_effects_formula(demo, "y ~ x1 + x2 + x3", family="logit", at="overall")

    print("\n=== GOODNESS-OF-FIT ===")
    X_mat = sm.add_constant(demo[["x1", "x2", "x3"]].astype(float))
    binary_gof(logit_res, demo["y"].values, X_mat)
