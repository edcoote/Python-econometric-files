# Econometrics Toolkit — Python
*Built for applied health economics research. Adapt by swapping in your own DataFrame and variable names.*

---

## Files

| File | Methods |
|------|---------|
| `01_regression.py` | OLS, robust/clustered SEs, WLS, 2SLS (IV), panel FE/RE, Hausman test |
| `02_binary_outcome_models.py` | Logit, Probit, CLogLog, marginal effects (AME/MEM), ordered logit/probit, multinomial logit, Hosmer-Lemeshow, ROC/AUC |
| `03_survival_analysis.py` | Kaplan-Meier, Nelson-Aalen, log-rank test, Cox PH, Schoenfeld residuals, AFT models (Weibull/log-normal/log-logistic), competing risks (Aalen-Johansen) |
| `04_matching.py` | PSM (nearest-neighbour, kernel), Mahalanobis matching, Coarsened Exact Matching (CEM), balance diagnostics (SMD, Love plot, overlap plot), ATT estimation |
| `05_count_did_rdd_iv.py` | Poisson, Negative Binomial, ZINB, Hurdle model, DiD (2×2 and event study), RDD (sharp, McCrary density test), IV 2SLS, weak instrument / DWH tests |
| `06_advanced_methods.py` | Mediation analysis (Baron-Kenny + bootstrap), quantile regression, mixed-effects (MLM), GEE, meta-regression (DL τ²), IPW/IPTW, Interrupted Time Series (ITS) |

---

## Installation

```bash
pip install pandas numpy statsmodels scipy matplotlib scikit-learn \
            lifelines linearmodels causalinference
```

---

## Quick-start pattern

Every file follows the same three-step structure:

```python
# 1. Load your data
df = pd.read_csv("your_data.csv")

# 2. Call the relevant function
result = run_cox(df,
                 duration_col="days_to_event",
                 event_col="event_flag",
                 covariates=["age", "sex", "treatment"])

# 3. Inspect and export
result.print_summary()
```

---

## Method selection guide

```
Outcome type
├── Continuous
│   ├── Single level          → OLS (01)
│   ├── Clustered / panel     → MLM or GEE (06), panel FE/RE (01)
│   ├── Distributional        → Quantile regression (06)
│   └── Interrupted series    → ITS (06)
│
├── Binary
│   ├── Logit / Probit        → (02)
│   ├── Marginal effects      → AME in (02)
│   └── Ordered / nominal     → Ordered logit, Multinomial logit (02)
│
├── Count
│   ├── Equidispersed         → Poisson (05)
│   ├── Overdispersed         → Negative Binomial (05)
│   └── Excess zeros          → ZINB or Hurdle (05)
│
└── Time-to-event
    ├── Non-parametric        → Kaplan-Meier (03)
    ├── Semi-parametric       → Cox PH (03)
    ├── Parametric            → AFT models (03)
    └── Competing risks       → Aalen-Johansen (03)

Causal inference
├── Observational data        → PSM / CEM / Mahalanobis (04), IPW (06)
├── Natural experiment        → DiD (05), RDD (05), IV (01, 05)
└── Mechanism                 → Mediation analysis (06)

Meta-analysis
└── Pooling / moderators      → Meta-regression (06)
```

---

## Notes for health economics research

- **NHS perspective**: use WLS with population weights where appropriate; prefer cluster-robust SEs for multi-site data.
- **CHEERS compliance**: document perspective, discount rates, and uncertainty analysis (PSA) separately from these base models.
- **Time-to-event**: always test the PH assumption (`test_ph_assumption`) before interpreting Cox HRs; consider AFT if PH violated.
- **Matching**: report Love plots and SMD table alongside matched estimates; CEM is often preferred over PSM in small samples.
- **Panels**: run Hausman test before choosing FE vs RE; for short panels with few time points, GEE may be more appropriate.
