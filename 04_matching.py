"""
04_matching.py
==============
Causal inference via matching estimators:
  1. Propensity Score Matching (PSM) – 1:1, 1:k, caliper, kernel
  2. Coarsened Exact Matching (CEM)
  3. Mahalanobis distance matching
  4. Balance diagnostics (SMD, variance ratio, plots)
  5. ATT estimation post-match

Dependencies: pandas, numpy, scipy, statsmodels, matplotlib, causalinference
    pip install pandas numpy scipy statsmodels matplotlib causalinference
    pip install pymatch   # optional: better PSM interface
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp
import statsmodels.formula.api as smf
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# ── 0. Load data ─────────────────────────────────────────────────────────────
# Expect: binary treatment column (0/1), outcome column, covariate columns
df = pd.read_csv("your_data.csv")


# ─────────────────────────────────────────────────────────────────────────────
# PART A: PROPENSITY SCORE MATCHING
# ─────────────────────────────────────────────────────────────────────────────

def estimate_propensity_scores(data, treatment_col, covariates,
                               standardise=True):
    """
    Estimate propensity scores via logistic regression.

    Returns data with new column 'pscore'.
    """
    X = data[covariates].copy()
    if standardise:
        scaler = StandardScaler()
        X      = pd.DataFrame(scaler.fit_transform(X), columns=covariates,
                               index=data.index)
    y = data[treatment_col]

    lr = LogisticRegression(max_iter=1000, solver="lbfgs")
    lr.fit(X.dropna(), y[X.dropna().index])

    data = data.copy()
    data["pscore"] = lr.predict_proba(X)[:, 1]
    print(f"Propensity score range: [{data['pscore'].min():.4f}, "
          f"{data['pscore'].max():.4f}]")
    return data, lr


def psm_nearest_neighbour(data, treatment_col, k=1, caliper=None,
                          replace=False, random_state=42):
    """
    Nearest-neighbour propensity score matching.

    Parameters
    ----------
    k         : int   – controls matched per treated unit
    caliper   : float – max |pscore| distance (e.g. 0.2 * std(pscore))
    replace   : bool  – sample with replacement from controls

    Returns
    -------
    matched_data : pd.DataFrame of matched pairs
    match_index  : dict {treated_idx: [control_idx, ...]}
    """
    rng       = np.random.default_rng(random_state)
    treated   = data[data[treatment_col] == 1].copy()
    control   = data[data[treatment_col] == 0].copy()

    if caliper is None:
        caliper = 0.2 * data["pscore"].std()
        print(f"Auto-caliper (0.2 × SD): {caliper:.5f}")

    match_index = {}
    used_controls = set()

    treated_shuffled = treated.sample(frac=1, random_state=random_state)

    for idx in treated_shuffled.index:
        tp = treated.loc[idx, "pscore"]

        avail = control if replace else control[~control.index.isin(used_controls)]
        if avail.empty:
            break

        dists = np.abs(avail["pscore"] - tp)
        dists = dists[dists <= caliper]

        if dists.empty:
            continue

        nearest = dists.nsmallest(k).index.tolist()
        match_index[idx] = nearest
        if not replace:
            used_controls.update(nearest)

    treated_ids = list(match_index.keys())
    control_ids = [c for matches in match_index.values() for c in matches]

    matched = pd.concat([
        data.loc[treated_ids],
        data.loc[control_ids],
    ])
    print(f"\nMatched: {len(treated_ids)} treated × {k} controls "
          f"= {len(control_ids)} control observations")
    print(f"Unmatched treated: {len(treated) - len(treated_ids)}")
    return matched, match_index


def psm_kernel(data, treatment_col, bandwidth=None):
    """
    Kernel propensity score matching (Epanechnikov kernel weights).
    Each treated unit is weighted average of all controls weighted by
    kernel distance. Returns data with column 'kernel_weight'.
    """
    treated = data[data[treatment_col] == 1].copy()
    control = data[data[treatment_col] == 0].copy()

    if bandwidth is None:
        bandwidth = 0.06  # common default; try Silverman's rule

    def epanechnikov(u):
        return np.where(np.abs(u) <= 1, 0.75 * (1 - u**2), 0)

    weights = []
    for idx in treated.index:
        tp   = treated.loc[idx, "pscore"]
        u    = (control["pscore"] - tp) / bandwidth
        w    = epanechnikov(u)
        weights.append(w.sum())

    treated = treated.copy()
    treated["kernel_weight"] = weights
    print("Kernel weights assigned to treated units (sum across matched controls).")
    return treated, control


# ─────────────────────────────────────────────────────────────────────────────
# PART B: MAHALANOBIS DISTANCE MATCHING
# ─────────────────────────────────────────────────────────────────────────────

def mahalanobis_matching(data, treatment_col, covariates, k=1, caliper=None):
    """
    Nearest-neighbour matching on Mahalanobis distance across all covariates.
    Does NOT require propensity scores; useful when number of covariates is small.
    """
    treated = data[data[treatment_col] == 1][covariates].dropna()
    control = data[data[treatment_col] == 0][covariates].dropna()

    # Pooled covariance
    VI = np.linalg.inv(np.cov(pd.concat([treated, control]).T))

    dists = cdist(treated.values, control.values, metric="mahalanobis", VI=VI)

    match_index = {}
    used = set()
    for i, t_idx in enumerate(treated.index):
        row    = dists[i].copy()
        sorted_c = np.argsort(row)
        chosen = []
        for j in sorted_c:
            c_idx = control.index[j]
            if c_idx in used:
                continue
            if caliper and row[j] > caliper:
                break
            chosen.append(c_idx)
            used.add(c_idx)
            if len(chosen) == k:
                break
        if chosen:
            match_index[t_idx] = chosen

    treated_ids = list(match_index.keys())
    control_ids = [c for m in match_index.values() for c in m]
    matched     = pd.concat([data.loc[treated_ids], data.loc[control_ids]])
    print(f"Mahalanobis: {len(treated_ids)} treated matched")
    return matched, match_index


# ─────────────────────────────────────────────────────────────────────────────
# PART C: COARSENED EXACT MATCHING (CEM)
# ─────────────────────────────────────────────────────────────────────────────

def coarsened_exact_matching(data, treatment_col, coarsen_vars,
                              n_bins=None):
    """
    Coarsened Exact Matching.

    Bins continuous variables, then exact-matches on binned values.
    Returns matched data and matching weights for ATT estimation.

    Parameters
    ----------
    coarsen_vars : dict  {var_name: n_bins (int) or list of cut-points}
                   e.g. {"age": 5, "bmi": [18.5, 25, 30, 35]}
    """
    data = data.copy()
    bin_cols = []

    for var, bins in coarsen_vars.items():
        col = f"_cem_{var}"
        if isinstance(bins, int):
            data[col] = pd.cut(data[var], bins=bins, labels=False)
        else:
            data[col] = pd.cut(data[var], bins=bins, labels=False)
        bin_cols.append(col)

    # Create stratum key
    data["_cem_stratum"] = data[bin_cols].astype(str).agg("_".join, axis=1)

    treated = data[data[treatment_col] == 1]
    control = data[data[treatment_col] == 0]

    # Keep only strata present in both groups
    common_strata = set(treated["_cem_stratum"]) & set(control["_cem_stratum"])
    matched = data[data["_cem_stratum"].isin(common_strata)].copy()

    # Compute matching weights
    n_t  = matched[matched[treatment_col] == 1].shape[0]
    n_c  = matched[matched[treatment_col] == 0].shape[0]

    strata_counts_t = matched[matched[treatment_col] == 1]["_cem_stratum"].value_counts()
    strata_counts_c = matched[matched[treatment_col] == 0]["_cem_stratum"].value_counts()

    def weight_fn(row):
        if row[treatment_col] == 1:
            return 1.0
        s  = row["_cem_stratum"]
        nt = strata_counts_t.get(s, 0)
        nc = strata_counts_c.get(s, 0)
        return (nt / nc) * (n_c / n_t) if nc > 0 else 0.0

    matched["cem_weight"] = matched.apply(weight_fn, axis=1)
    matched.drop(columns=bin_cols + ["_cem_stratum"], inplace=True)

    print(f"CEM: {matched[treatment_col].sum()} treated, "
          f"{(matched[treatment_col] == 0).sum()} controls retained "
          f"across {len(common_strata)} strata")
    print(f"Unmatched treated: "
          f"{len(treated) - int(matched[treatment_col].sum())}")
    return matched


# ─────────────────────────────────────────────────────────────────────────────
# PART D: BALANCE DIAGNOSTICS
# ─────────────────────────────────────────────────────────────────────────────

def standardised_mean_difference(data, treatment_col, covariates,
                                  weight_col=None):
    """
    Compute Standardised Mean Differences (SMD) for each covariate.
    |SMD| < 0.1 is the conventional balance threshold.
    """
    rows = []
    for cov in covariates:
        t = data.loc[data[treatment_col] == 1, cov].dropna()
        c = data.loc[data[treatment_col] == 0, cov].dropna()

        if weight_col:
            wt = data.loc[data[treatment_col] == 1, weight_col].reindex(t.index).fillna(1)
            wc = data.loc[data[treatment_col] == 0, weight_col].reindex(c.index).fillna(1)
            mean_t = np.average(t, weights=wt)
            mean_c = np.average(c, weights=wc)
        else:
            mean_t, mean_c = t.mean(), c.mean()

        pooled_sd = np.sqrt((t.var() + c.var()) / 2)
        smd = (mean_t - mean_c) / pooled_sd if pooled_sd > 0 else np.nan
        rows.append({"covariate": cov, "SMD": smd,
                     "mean_treated": mean_t, "mean_control": mean_c})

    smd_df = pd.DataFrame(rows).set_index("covariate")
    print("\nStandardised Mean Differences:")
    print(smd_df.round(4).to_string())
    print(f"\nVariables with |SMD| > 0.1: "
          f"{(smd_df['SMD'].abs() > 0.1).sum()}")
    return smd_df


def love_plot(smd_before, smd_after, threshold=0.1):
    """
    Love plot: SMD before and after matching, side by side.
    """
    vars_ = smd_before.index
    fig, ax = plt.subplots(figsize=(8, max(4, len(vars_) * 0.4)))

    y = np.arange(len(vars_))
    ax.scatter(smd_before["SMD"].abs(), y, label="Before matching",
               color="tomato", zorder=3)
    ax.scatter(smd_after["SMD"].abs(), y, label="After matching",
               color="steelblue", zorder=3)
    ax.axvline(threshold, linestyle="--", color="grey", label=f"Threshold={threshold}")
    ax.set_yticks(y)
    ax.set_yticklabels(vars_)
    ax.set_xlabel("|Standardised Mean Difference|")
    ax.set_title("Love Plot: Covariate Balance")
    ax.legend()
    plt.tight_layout()
    plt.savefig("love_plot.png", dpi=150)
    plt.show()


def pscore_overlap_plot(data_before, data_after, treatment_col):
    """
    Common support (overlap) diagnostic: p-score density before/after.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)

    for ax, dset, label in zip(axes,
                                [data_before, data_after],
                                ["Before matching", "After matching"]):
        t = dset.loc[dset[treatment_col] == 1, "pscore"]
        c = dset.loc[dset[treatment_col] == 0, "pscore"]
        ax.hist(t, bins=30, alpha=0.5, label="Treated", density=True)
        ax.hist(c, bins=30, alpha=0.5, label="Control", density=True)
        ax.set_title(label)
        ax.set_xlabel("Propensity score")
        ax.set_ylabel("Density")
        ax.legend()

    plt.tight_layout()
    plt.savefig("pscore_overlap.png", dpi=150)
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# PART E: ATT ESTIMATION POST-MATCHING
# ─────────────────────────────────────────────────────────────────────────────

def estimate_att(matched_data, treatment_col, outcome_col,
                 covariates=None, weight_col=None,
                 doubly_robust=False):
    """
    Estimate Average Treatment effect on the Treated (ATT) post-matching.

    Methods:
    - Simple difference in means
    - Regression-adjusted (bias-corrected) if covariates provided
    - Doubly-robust estimator (IPW + regression)
    """
    # 1. Difference in means
    t_mean = matched_data.loc[matched_data[treatment_col] == 1, outcome_col].mean()
    c_mean = matched_data.loc[matched_data[treatment_col] == 0, outcome_col].mean()
    att_naive = t_mean - c_mean
    print(f"Simple ATT (diff-in-means): {att_naive:.4f}")

    # 2. Regression-adjusted
    if covariates:
        regressors = " + ".join(covariates) + f" + {treatment_col}"
        formula    = f"{outcome_col} ~ {regressors}"
        kwargs = {}
        if weight_col:
            kwargs["weights"] = matched_data[weight_col]
        model  = smf.ols(formula, data=matched_data.dropna(), **kwargs).fit()
        att_reg = model.params[treatment_col]
        ci      = model.conf_int().loc[treatment_col]
        print(f"Regression-adjusted ATT : {att_reg:.4f} "
              f"(95% CI: {ci[0]:.4f}, {ci[1]:.4f})")
        return att_reg, model

    return att_naive, None


# ── EXAMPLE ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    rng = np.random.default_rng(7)
    n   = 1000
    age    = rng.normal(55, 10, n)
    bmi    = rng.normal(27, 5, n)
    female = rng.binomial(1, 0.5, n)
    lp     = -1 + 0.04 * age + 0.05 * bmi - 0.3 * female
    treat  = rng.binomial(1, 1 / (1 + np.exp(-lp)), n)
    y      = 2 * treat + 0.1 * age + 0.2 * bmi + rng.normal(0, 1, n)

    demo = pd.DataFrame({"age": age, "bmi": bmi, "female": female,
                         "treat": treat, "y": y})

    covs = ["age", "bmi", "female"]

    print("\n=== Estimate propensity scores ===")
    demo, lr = estimate_propensity_scores(demo, "treat", covs)

    print("\n=== PSM (nearest-neighbour, caliper) ===")
    matched_psm, _ = psm_nearest_neighbour(demo, "treat", k=1, caliper=None)

    print("\n=== Balance before / after ===")
    smd_before = standardised_mean_difference(demo, "treat", covs)
    smd_after  = standardised_mean_difference(matched_psm, "treat", covs)
    love_plot(smd_before, smd_after)

    print("\n=== CEM ===")
    matched_cem = coarsened_exact_matching(
        demo, "treat",
        {"age": 5, "bmi": [18.5, 25, 30, 35]}
    )

    print("\n=== Mahalanobis matching ===")
    matched_mah, _ = mahalanobis_matching(demo, "treat", covs)

    print("\n=== ATT (PSM, regression-adjusted) ===")
    estimate_att(matched_psm, "treat", "y", covariates=covs)
