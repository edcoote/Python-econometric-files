"""
03_survival_analysis.py
=======================
Survival analysis toolkit:
  - Kaplan-Meier estimator (with log-rank tests)
  - Nelson-Aalen cumulative hazard
  - Cox Proportional Hazards regression
  - Schoenfeld residuals (PH assumption test)
  - Parametric AFT models (Weibull, log-normal, log-logistic)
  - Time-varying covariates in Cox
  - Competing risks (Fine-Gray subdistribution hazard)

Dependencies: lifelines, pandas, numpy, matplotlib, scipy
    pip install lifelines pandas numpy matplotlib scipy
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import (
    KaplanMeierFitter, NelsonAalenFitter,
    CoxPHFitter, WeibullAFTFitter,
    LogNormalAFTFitter, LogLogisticAFTFitter,
)
from lifelines.statistics import (
    logrank_test, multivariate_logrank_test,
    proportional_hazard_test,
)
from lifelines.utils import to_long_format, add_covariate_to_timeline


# ── 0. Load data ─────────────────────────────────────────────────────────────
# Expect columns: duration (time-to-event), event (1=event, 0=censored),
# plus covariate columns.
df = pd.read_csv("your_data.csv")


# ── 1. Kaplan-Meier ───────────────────────────────────────────────────────────
def kaplan_meier(data, duration_col, event_col,
                 group_col=None, plot=True, ci=True,
                 title="Kaplan-Meier Survival Curve"):
    """
    Kaplan-Meier survival estimate, optionally stratified by group_col.
    Produces a publication-ready plot and returns fitted object(s).

    Parameters
    ----------
    data         : pd.DataFrame
    duration_col : str – follow-up time
    event_col    : str – event indicator (1=event, 0=censored)
    group_col    : str | None – stratification variable
    ci           : bool – plot 95% confidence bands
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    results = {}

    if group_col is None:
        kmf = KaplanMeierFitter()
        kmf.fit(data[duration_col], event_observed=data[event_col],
                label="All patients")
        kmf.plot_survival_function(ax=ax, ci_show=ci)
        results["all"] = kmf
        print(kmf.median_survival_time_)
        print(kmf.event_table)

    else:
        groups = data[group_col].unique()
        fitted = []
        for g in sorted(groups):
            mask = data[group_col] == g
            kmf  = KaplanMeierFitter()
            kmf.fit(data.loc[mask, duration_col],
                    event_observed=data.loc[mask, event_col],
                    label=str(g))
            kmf.plot_survival_function(ax=ax, ci_show=ci)
            results[g] = kmf
            fitted.append(kmf)
            print(f"\nGroup = {g}")
            print(f"  Median survival: {kmf.median_survival_time_:.2f}")

        # Log-rank test (two groups)
        if len(groups) == 2:
            g0, g1 = sorted(groups)
            lr = logrank_test(
                data.loc[data[group_col] == g0, duration_col],
                data.loc[data[group_col] == g1, duration_col],
                event_observed_A=data.loc[data[group_col] == g0, event_col],
                event_observed_B=data.loc[data[group_col] == g1, event_col],
            )
            print(f"\nLog-rank test: stat={lr.test_statistic:.4f}, "
                  f"p={lr.p_value:.4f}")
            ax.set_title(f"{title}\n(log-rank p = {lr.p_value:.4f})")
        else:
            # Multivariate log-rank
            mlr = multivariate_logrank_test(
                data[duration_col], data[group_col],
                event_col=data[event_col]
            )
            print(f"\nMultivariate log-rank: p={mlr.p_value:.4f}")
            ax.set_title(f"{title}\n(log-rank p = {mlr.p_value:.4f})")

    ax.set_xlabel("Time")
    ax.set_ylabel("Survival probability S(t)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    if plot:
        plt.savefig("kaplan_meier.png", dpi=150)
        plt.show()
    return results


# ── 2. Nelson-Aalen cumulative hazard ─────────────────────────────────────────
def nelson_aalen(data, duration_col, event_col, group_col=None):
    """
    Nelson-Aalen non-parametric cumulative hazard estimate.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    if group_col is None:
        naf = NelsonAalenFitter()
        naf.fit(data[duration_col], event_observed=data[event_col])
        naf.plot_cumulative_hazard(ax=ax)
    else:
        for g in sorted(data[group_col].unique()):
            mask = data[group_col] == g
            naf  = NelsonAalenFitter()
            naf.fit(data.loc[mask, duration_col],
                    event_observed=data.loc[mask, event_col],
                    label=str(g))
            naf.plot_cumulative_hazard(ax=ax)

    ax.set_title("Nelson-Aalen Cumulative Hazard")
    ax.set_xlabel("Time")
    ax.set_ylabel("Cumulative hazard H(t)")
    plt.tight_layout()
    plt.savefig("nelson_aalen.png", dpi=150)
    plt.show()


# ── 3. Cox Proportional Hazards ───────────────────────────────────────────────
def run_cox(data, duration_col, event_col, covariates,
            penalizer=0.0, l1_ratio=0.0,
            strata_col=None, robust=False, cluster_col=None):
    """
    Cox PH regression.

    Parameters
    ----------
    penalizer  : float – ridge (l1_ratio=0) or elastic-net penalty
    l1_ratio   : float – 0=ridge, 1=lasso
    strata_col : str   – stratify baseline hazard (relaxes PH assumption)
    robust     : bool  – robust sandwich SEs
    cluster_col: str   – cluster-robust SEs

    Returns
    -------
    CoxPHFitter result
    """
    cph = CoxPHFitter(
        penalizer=penalizer,
        l1_ratio=l1_ratio,
        strata=strata_col,
    )

    cols = [duration_col, event_col] + covariates
    if strata_col and strata_col not in covariates:
        cols.append(strata_col)

    fit_kwargs = {}
    if cluster_col:
        fit_kwargs["cluster_col"] = cluster_col
    if robust:
        fit_kwargs["robust"] = True

    cph.fit(
        data[cols].dropna(),
        duration_col=duration_col,
        event_col=event_col,
        **fit_kwargs,
    )

    cph.print_summary(decimals=4)
    return cph


# ── 4. Proportional-hazards assumption (Schoenfeld residuals) ─────────────────
def test_ph_assumption(cox_model, data, duration_col, event_col, covariates,
                       plot=True):
    """
    Test PH assumption via scaled Schoenfeld residuals.
    H0: hazard ratio constant over time (PH holds).
    Reject H0 → consider time-interactions or stratification.
    """
    results = proportional_hazard_test(
        cox_model,
        data[[duration_col, event_col] + covariates].dropna(),
        time_transform="rank",
    )
    print("\nSchoenfeld residuals test:")
    print(results.summary)

    if plot:
        cox_model.check_assumptions(
            data[[duration_col, event_col] + covariates].dropna(),
            p_value_threshold=0.05,
            show_plots=True,
        )
    return results


# ── 5. Cox with time × covariate interaction (violated PH) ───────────────────
def cox_time_interaction(data, duration_col, event_col, covariates,
                         interaction_var):
    """
    Add time × covariate interaction to handle PH violation.
    Creates a new column: interaction_var * log(time).
    """
    data = data.copy()
    data[f"{interaction_var}_x_logt"] = (
        data[interaction_var] * np.log(data[duration_col].clip(lower=0.001))
    )
    extended_covariates = covariates + [f"{interaction_var}_x_logt"]
    return run_cox(data, duration_col, event_col, extended_covariates)


# ── 6. Parametric AFT models ──────────────────────────────────────────────────
def run_aft(data, duration_col, event_col, covariates,
            distribution="weibull"):
    """
    Accelerated Failure Time models.

    distribution : 'weibull' | 'lognormal' | 'loglogistic'

    AFT interpretation: exp(coef) is the time ratio —
    multiplicative effect on survival time rather than hazard.
    """
    aft_map = {
        "weibull":    WeibullAFTFitter,
        "lognormal":  LogNormalAFTFitter,
        "loglogistic":LogLogisticAFTFitter,
    }
    if distribution not in aft_map:
        raise ValueError(f"distribution must be one of {list(aft_map)}")

    aft = aft_map[distribution]()
    cols = [duration_col, event_col] + covariates
    aft.fit(data[cols].dropna(), duration_col=duration_col, event_col=event_col)
    aft.print_summary(decimals=4)
    return aft


# ── 7. Competing risks (Fine-Gray subdistribution hazard) ─────────────────────
def run_competing_risks(data, duration_col, event_col, covariates,
                        event_of_interest=1):
    """
    Fine-Gray model for competing risks via lifelines AalenJohansenFitter
    (cumulative incidence) and CauseSpecificHazardFitter.

    lifelines does not implement Fine-Gray directly; use the Aalen-Johansen
    estimator for non-parametric CIF and cause-specific Cox for regression.

    For a full Fine-Gray implementation, consider the 'scikit-survival' or
    'R-via-rpy2' route.
    """
    from lifelines import AalenJohansenFitter

    ajf = AalenJohansenFitter(calculate_variance=True)
    ajf.fit(data[duration_col], data[event_col], event_of_interest=event_of_interest)
    ajf.plot()
    plt.title("Aalen-Johansen Cumulative Incidence Function")
    plt.tight_layout()
    plt.savefig("aalen_johansen.png", dpi=150)
    plt.show()

    print("\nNote: for regression on the subdistribution hazard (Fine-Gray),")
    print("consider scikit-survival's FineAndGray or rpy2 → cmprsk::crr.")
    return ajf


# ── EXAMPLE ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from lifelines.datasets import load_rossi

    rossi = load_rossi()
    # duration_col='week', event_col='arrest', covariates include fin, age, etc.

    print("\n=== KAPLAN-MEIER by financial aid ===")
    kaplan_meier(rossi, "week", "arrest", group_col="fin")

    print("\n=== COX REGRESSION ===")
    covs = ["fin", "age", "race", "wexp", "mar", "paro", "prio"]
    cox  = run_cox(rossi, "week", "arrest", covs)

    print("\n=== PH ASSUMPTION TEST ===")
    test_ph_assumption(cox, rossi, "week", "arrest", covs, plot=False)

    print("\n=== WEIBULL AFT ===")
    run_aft(rossi, "week", "arrest", covs, distribution="weibull")
