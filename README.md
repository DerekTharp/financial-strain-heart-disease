# Financial Strain and Health Outcomes in Older US Adults

## Study Design

- **Design:** Prospective cohort study
- **Data Source:** Health and Retirement Study (HRS), Wave 8 (2006) through Wave 16 (2022)
- **Sample:** Adults aged 50+ years who completed the Leave-Behind Questionnaire
- **Follow-up:** Up to 16 years
- **Exposure:** Ongoing financial strain (binary: high vs low/no strain)
- **Primary outcome:** All-cause mortality
- **Secondary outcome:** Incident heart disease among participants free of CVD at baseline

Sample sizes, event counts, and results are reported in the manuscript and generated output tables.

## Reproduction

### Requirements

- **Python 3.13** with packages listed in `requirements.txt`
- **Stata 18** (StataSE or higher) for competing risks analysis (script 07)
- **Data:** RAND HRS Longitudinal File v1 (2022) and CAMS (see Data Access below)

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run order

Scripts must be run in this order. Each script reads from `output/` and writes back to `output/`.

| Step | Script | Reads | Creates |
|------|--------|-------|---------|
| 1 | `01_primary_analysis.py` | RAND HRS `.dta` | `output/analytic_sample_v5.csv`, `output/tables/table1_baseline_v5.csv`, `table2_mortality_revised.csv`, `table3_age_stratified_revised.csv`, `table4_cardiac_revised.csv`, `results_manifest_v5.json` |
| 2 | `03_secondary_analysis.py` | `analytic_sample_v5.csv`, RAND HRS `.dta` | `participant_flow_v6.csv`, `etable_selection_bias_v6.csv`, `etable_absolute_risks_v6.csv`, `table2_mortality_v6.csv`, `cardiac_competing_risks_v6.dta`, `07_competing_risks_heart_disease.do` |
| 3 | `04_flow_diagram.py` | `participant_flow_v6.csv` | `eFigure1_Flow_Diagram_v6.pdf/.png` |
| 4 | `05_sensitivity_weighted.py` | `analytic_sample_v5.csv`, RAND HRS `.dta` | `etable_ph_diagnostics_v7.csv`, `etable5_age_specific_hrs_v7.csv`, `etable_weighted_estimates_v7.csv`, `etable_lbq_selection_v7.csv` |
| 5 | `02_figures.py` | `analytic_sample_v5.csv`, `results_manifest_v5.json` | `Figure1_KM_Mortality_v5.pdf`, `Figure2_Forest_v5.pdf`, `eFigure3_Age_Stratified_v5.pdf`, `eFigure4_KM_Cardiac_v5.pdf`, `eFigure_PS_overlap.png` |
| 6 | `06_sensitivity_clustering.py` | `analytic_sample_v5.csv` | `etable_standardized_risks_v8.csv`, `etable_household_clustering_v8.csv` |
| 7 | `07_competing_risks_heart_disease.do` (Stata) | `cardiac_competing_risks_v6.dta` | `fine_gray_results_v6.txt` |

### Data access

The Health and Retirement Study data are publicly available but require a free registration:

- **RAND HRS Longitudinal File:** https://www.rand.org/well-being/social-and-behavioral-policy/centers/aging/dataprod/hrs-data.html
- **HRS main site:** https://hrs.isr.umich.edu/

Users must obtain the data independently under the HRS data use agreement. Place the files as follows:

- `randhrs1992_2022v1_STATA/randhrs1992_2022v1.dta` — RAND HRS Longitudinal File (v1, 2022 release)
- `randcams_2001_2021v1/` — RAND CAMS data (used for consumption variables)

## Directory Structure

```
Fin Stress-Health/
├── 01_primary_analysis.py
├── 02_figures.py
├── 03_secondary_analysis.py
├── 04_flow_diagram.py
├── 05_sensitivity_weighted.py
├── 06_sensitivity_clustering.py
├── 07_competing_risks_heart_disease.do
├── requirements.txt
├── README.md
├── variable_list.csv
├── manuscript/                    # Current manuscript
├── output/                        # Generated tables, figures, data
├── submission/                    # Final submission files
├── randhrs1992_2022v1_STATA/      # RAND HRS Longitudinal File (not tracked)
├── randcams_2001_2021v1/          # CAMS consumption data (not tracked)
├── hrs-codebooks/                 # HRS documentation
└── archive/                       # Historical scripts, old manuscripts,
                                   # peer review packages, revision notes
```

## Statistical Methods

- Cox proportional hazards regression (sequential covariate adjustment)
- Propensity score matching (1:1 nearest-neighbor without replacement)
- Fine-Gray subdistribution hazards for competing risks (Stata)
- E-value sensitivity analysis for unmeasured confounding
- Dose-response analysis (4-level ordinal exposure)
- Age effect modification (binary and continuous interaction)
- Survey-weighted estimates using HRS Leave-Behind Questionnaire respondent weights
- Covariate-standardized absolute risks
- Household-clustered robust standard errors

## Citation

If using this analysis code, please cite:
- The Health and Retirement Study
- The RAND HRS data files

## Contact

[Author information to be added]
