#!/usr/bin/env python3
"""
02_figures.py
Figure generation for Financial Strain and All-Cause Mortality study.

Figures:
1. Kaplan-Meier survival curves by financial strain status (Figure 1)
2. Forest plot of hazard ratios across models and subgroups (Figure 2)
3. KM curves for cardiac mortality (eFigure)
4. Age-stratified KM curves (eFigure)

Author: Derek Tharp
Date: February 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import json

# Paths
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / 'output'
FIGURES_DIR = OUTPUT_DIR / 'figures'
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def format_p(p, prefix=True):
    """Format P-value per JAMA style: no leading zero, proper rounding."""
    if p < 0.001:
        val = '<.001'
    elif p < 0.01:
        val = f'{p:.3f}'[1:]
    elif 0.045 < p < 0.055:
        # Report borderline P values to 3 decimals for clarity
        val = f'{p:.3f}'[1:]
    else:
        val = f'{round(p, 2):.2f}'[1:]
    if prefix:
        return f'P {"" if val.startswith("<") else "= "}{val}'
    return val

# Load the analytic sample
print("Loading analytic sample...")
df = pd.read_csv(OUTPUT_DIR / 'analytic_sample_v5.csv')
print(f"Loaded {len(df)} observations")

# Load results manifest
with open(OUTPUT_DIR / 'results_manifest_v5.json', 'r') as f:
    results = json.load(f)

# ============================================================================
# FIGURE 1: Kaplan-Meier Curves for All-Cause Mortality
# ============================================================================

print("\n" + "="*80)
print("FIGURE 1: Kaplan-Meier Mortality Curves (Revised)")
print("="*80)

fig, ax = plt.subplots(figsize=(10, 7), dpi=150)
fig.subplots_adjust(bottom=0.22)

# Use complete cases for KM
km_vars = ['followup_years', 'died', 'fin_strain_binary']
df_km = df[km_vars].dropna()

# Fit KM curves
kmf_no = KaplanMeierFitter()
kmf_yes = KaplanMeierFitter()

df_no = df_km[df_km['fin_strain_binary'] == 0]
df_yes = df_km[df_km['fin_strain_binary'] == 1]

kmf_no.fit(df_no['followup_years'], df_no['died'], label='No/Low Financial Strain')
kmf_yes.fit(df_yes['followup_years'], df_yes['died'], label='High Financial Strain')

# Plot
kmf_no.plot_survival_function(ax=ax, color='#2166AC', linewidth=2, ci_show=True, ci_alpha=0.15)
kmf_yes.plot_survival_function(ax=ax, color='#B2182B', linewidth=2, ci_show=True, ci_alpha=0.15)

# Log-rank test
lr_result = logrank_test(df_no['followup_years'], df_yes['followup_years'],
                         df_no['died'], df_yes['died'])

# Format P-value per JAMA style
p_str = format_p(lr_result.p_value, prefix=True)

# Style
ax.set_xlabel('Years Since Baseline', fontsize=12)
ax.set_ylabel('Survival Probability', fontsize=11)
ax.set_title('', fontsize=12)  # No title - caption will provide
ax.set_xlim(0, 17)
ax.set_ylim(0.4, 1.0)
ax.legend(loc='lower left', fontsize=10, frameon=True, fancybox=False, edgecolor='gray')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Add number at risk table below the plot
time_points = [0, 4, 8, 12, 16]
n_at_risk_no = []
n_at_risk_yes = []

for t in time_points:
    n_at_risk_no.append(int((df_no['followup_years'] >= t).sum()))
    n_at_risk_yes.append(int((df_yes['followup_years'] >= t).sum()))

# Place risk table in the space below the axes using figure-level transforms
y_header = -0.14
y_row1 = -0.22
y_row2 = -0.30
ax.text(-0.5, y_header, 'No. at risk', fontsize=9, fontweight='bold', ha='right',
        transform=ax.get_xaxis_transform(), clip_on=False)
ax.text(-0.5, y_row1, 'No/Low strain', fontsize=9, ha='right', color='#2166AC',
        transform=ax.get_xaxis_transform(), clip_on=False)
ax.text(-0.5, y_row2, 'High strain', fontsize=9, ha='right', color='#B2182B',
        transform=ax.get_xaxis_transform(), clip_on=False)

for i, t in enumerate(time_points):
    ax.text(t, y_row1, str(n_at_risk_no[i]), fontsize=9, ha='center', color='#2166AC',
            transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text(t, y_row2, str(n_at_risk_yes[i]), fontsize=9, ha='center', color='#B2182B',
            transform=ax.get_xaxis_transform(), clip_on=False)

# Save
for fmt in ['pdf', 'png']:
    plt.savefig(FIGURES_DIR / f'Figure1_KM_Mortality_v5.{fmt}',
                dpi=300 if fmt == 'png' else None, bbox_inches='tight')
print(f"  Saved Figure 1 (N={len(df_km)}, Log-rank {p_str})")
plt.close()

# ============================================================================
# FIGURE 2: Forest Plot of All Results
# ============================================================================

print("\n" + "="*80)
print("FIGURE 2: Forest Plot (Comprehensive)")
print("="*80)

# Build forest plot data from results manifest (not hard-coded)
def _get(d, *keys, default=np.nan):
    """Safely traverse nested dict, returning default if any key missing."""
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return default
    return d

r = results
forest_data = [
    # (Label, HR, CI_lower, CI_upper, P, Group)
    ('Primary Analysis (Model 3b)',
     _get(r, 'primary_result_model3b', 'hr'),
     _get(r, 'primary_result_model3b', 'ci_lower'),
     _get(r, 'primary_result_model3b', 'ci_upper'),
     _get(r, 'primary_result_model3b', 'p_value'),
     'Primary'),
    ('', np.nan, np.nan, np.nan, np.nan, ''),
    ('Age-Stratified Analyses', np.nan, np.nan, np.nan, np.nan, 'Header'),
    ('  Age <65 years',
     _get(r, 'age_interaction', 'under65_hr'),
     _get(r, 'age_interaction', 'under65_ci_lower'),
     _get(r, 'age_interaction', 'under65_ci_upper'),
     _get(r, 'age_interaction', 'under65_p'),
     'Age'),
    ('  Age ≥65 years',
     _get(r, 'age_interaction', 'over65_hr'),
     _get(r, 'age_interaction', 'over65_ci_lower'),
     _get(r, 'age_interaction', 'over65_ci_upper'),
     _get(r, 'age_interaction', 'over65_p'),
     'Age'),
    ('', np.nan, np.nan, np.nan, np.nan, ''),
    ('Sensitivity Analyses', np.nan, np.nan, np.nan, np.nan, 'Header'),
    ('  Model 3 (no SES)',
     _get(r, 'sensitivity_analyses', 'model3_no_ses', 'hr'),
     _get(r, 'sensitivity_analyses', 'model3_no_ses', 'ci_lower'),
     _get(r, 'sensitivity_analyses', 'model3_no_ses', 'ci_upper'),
     _get(r, 'sensitivity_analyses', 'model3_no_ses', 'p_value'),
     'Sensitivity'),
    ('  Model 4 (+ CES-D)',
     _get(r, 'sensitivity_analyses', 'cesd_confounder', 'hr'),
     _get(r, 'sensitivity_analyses', 'cesd_confounder', 'ci_lower'),
     _get(r, 'sensitivity_analyses', 'cesd_confounder', 'ci_upper'),
     _get(r, 'sensitivity_analyses', 'cesd_confounder', 'p_value'),
     'Sensitivity'),
    ('  PS-matched',
     _get(r, 'sensitivity_analyses', 'ps_matched', 'hr'),
     _get(r, 'sensitivity_analyses', 'ps_matched', 'ci_lower'),
     _get(r, 'sensitivity_analyses', 'ps_matched', 'ci_upper'),
     _get(r, 'sensitivity_analyses', 'ps_matched', 'p_value'),
     'Sensitivity'),
    ('  Exclude 1-year deaths',
     _get(r, 'sensitivity_analyses', 'exclude_1yr', 'hr'),
     _get(r, 'sensitivity_analyses', 'exclude_1yr', 'ci_lower'),
     _get(r, 'sensitivity_analyses', 'exclude_1yr', 'ci_upper'),
     _get(r, 'sensitivity_analyses', 'exclude_1yr', 'p_value'),
     'Sensitivity'),
    ('  Exclude 2-year deaths',
     _get(r, 'sensitivity_analyses', 'exclude_2yr', 'hr'),
     _get(r, 'sensitivity_analyses', 'exclude_2yr', 'ci_lower'),
     _get(r, 'sensitivity_analyses', 'exclude_2yr', 'ci_upper'),
     _get(r, 'sensitivity_analyses', 'exclude_2yr', 'p_value'),
     'Sensitivity'),
    ('', np.nan, np.nan, np.nan, np.nan, ''),
    ('Incident Heart Disease', np.nan, np.nan, np.nan, np.nan, 'Header'),
    ('  Cause-specific HR',
     _get(r, 'cardiac', 'cause_specific', 'hr'),
     _get(r, 'cardiac', 'cause_specific', 'ci_lower'),
     _get(r, 'cardiac', 'cause_specific', 'ci_upper'),
     _get(r, 'cardiac', 'cause_specific', 'p_value'),
     'Cardiac'),
]

# Warn about any missing manifest entries
for label, hr, ci_lo, ci_hi, p, group in forest_data:
    if group and group not in ('', 'Header') and pd.isna(hr):
        print(f"  WARNING: Missing manifest data for '{label}' — update manifest after reanalysis")

fig, ax = plt.subplots(figsize=(10, 8), dpi=150)

y_positions = []
y_pos = len(forest_data)

for i, (label, hr, ci_lo, ci_hi, p, group) in enumerate(forest_data):
    y = y_pos - i
    y_positions.append(y)

    if pd.isna(hr):
        if group == 'Header':
            ax.text(0.05, y, label, fontsize=10, fontweight='bold', va='center', transform=ax.get_yaxis_transform())
        continue

    # Plot point estimate
    color = '#2166AC' if group == 'Primary' else '#666666'
    marker_size = 100 if group == 'Primary' else 60

    ax.scatter(hr, y, s=marker_size, color=color, zorder=3, marker='s')

    # Plot CI
    ax.plot([ci_lo, ci_hi], [y, y], color=color, linewidth=2, zorder=2)

    # Add label
    ax.text(0.05, y, label, fontsize=9, va='center', transform=ax.get_yaxis_transform())

    # Add HR (CI) and P on right
    hr_text = f'{hr:.2f} ({ci_lo:.2f}-{ci_hi:.2f})'
    p_text = format_p(p, prefix=False)

    ax.text(1.8, y, hr_text, fontsize=9, va='center', ha='right')
    ax.text(2.0, y, p_text, fontsize=9, va='center', ha='center')

# Reference line at HR=1
ax.axvline(x=1, color='gray', linestyle='--', linewidth=1, zorder=1)

# Styling
ax.set_xlim(0.5, 2.2)
ax.set_ylim(0, len(forest_data) + 1)
ax.set_xlabel('Hazard Ratio (95% CI)', fontsize=11)
ax.set_yticks([])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False)

# Add column headers
ax.text(1.8, len(forest_data) + 0.5, 'HR (95% CI)', fontsize=10, fontweight='bold', ha='right')
ax.text(2.0, len(forest_data) + 0.5, 'P', fontsize=10, fontweight='bold', ha='center')

plt.tight_layout()

for fmt in ['pdf', 'png']:
    plt.savefig(FIGURES_DIR / f'Figure2_Forest_v5.{fmt}',
                dpi=300 if fmt == 'png' else None, bbox_inches='tight')
print("  Saved Figure 2")
plt.close()

# ============================================================================
# eFIGURE 4: Kaplan-Meier Curves for Incident Heart Disease
# ============================================================================

print("\n" + "="*80)
print("eFigure 4: Kaplan-Meier Cardiac Curves (Revised)")
print("="*80)

# Filter to CVD-free at baseline with complete covariates (matching N=4956 in Cox models)
cardiac_model_covars = ['age', 'female', 'race_nh_black', 'race_hispanic', 'race_nh_other',
                        'education_yrs', 'married_partnered', 'current_smoker', 'bmi',
                        'baseline_hypertension', 'baseline_diabetes',
                        'asinh_income', 'asinh_wealth']
df_cardiac = df[(df['baseline_heart'] == 0) & (df['baseline_stroke'] == 0)].copy()
cardiac_keep = ['cardiac_followup_years', 'incident_heart', 'fin_strain_binary'] + cardiac_model_covars
df_cardiac = df_cardiac[cardiac_keep].dropna()
df_cardiac = df_cardiac[df_cardiac['cardiac_followup_years'] > 0]
df_cardiac = df_cardiac[['cardiac_followup_years', 'incident_heart', 'fin_strain_binary']].copy()
df_cardiac = df_cardiac.rename(columns={'cardiac_followup_years': 'followup_years'})

fig, ax = plt.subplots(figsize=(10, 7), dpi=150)
fig.subplots_adjust(bottom=0.22)

# Fit KM curves
kmf_no = KaplanMeierFitter()
kmf_yes = KaplanMeierFitter()

df_c_no = df_cardiac[df_cardiac['fin_strain_binary'] == 0]
df_c_yes = df_cardiac[df_cardiac['fin_strain_binary'] == 1]

# Plot 1 − KM survival (cause-specific: death censored, not a competing risks CIF)
kmf_no.fit(df_c_no['followup_years'], df_c_no['incident_heart'], label='No/Low Financial Strain')
kmf_yes.fit(df_c_yes['followup_years'], df_c_yes['incident_heart'], label='High Financial Strain')

ci_no = kmf_no.confidence_interval_survival_function_
ci_yes = kmf_yes.confidence_interval_survival_function_
ci_no_upper = ci_no.filter(like='upper').iloc[:, 0].values
ci_no_lower = ci_no.filter(like='lower').iloc[:, 0].values
ci_yes_upper = ci_yes.filter(like='upper').iloc[:, 0].values
ci_yes_lower = ci_yes.filter(like='lower').iloc[:, 0].values

ax.plot(kmf_no.timeline, 1 - kmf_no.survival_function_.values.flatten(),
        color='#2166AC', linewidth=2, label='No/Low Financial Strain')
ax.fill_between(kmf_no.timeline, 1 - ci_no_upper, 1 - ci_no_lower,
                color='#2166AC', alpha=0.15)
ax.plot(kmf_yes.timeline, 1 - kmf_yes.survival_function_.values.flatten(),
        color='#B2182B', linewidth=2, label='High Financial Strain')
ax.fill_between(kmf_yes.timeline, 1 - ci_yes_upper, 1 - ci_yes_lower,
                color='#B2182B', alpha=0.15)

# Log-rank test
lr_cardiac = logrank_test(df_c_no['followup_years'], df_c_yes['followup_years'],
                          df_c_no['incident_heart'], df_c_yes['incident_heart'])

p_str_c = format_p(lr_cardiac.p_value, prefix=True)

# Style
ax.set_xlabel('Years Since Baseline', fontsize=12)
ax.set_ylabel('1 − Kaplan-Meier Survival (Heart Disease)', fontsize=11)
ax.set_xlim(0, 17)
ax.set_ylim(0, 0.5)
ax.legend(loc='upper left', fontsize=10, frameon=True, fancybox=False, edgecolor='gray')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Number at risk below the plot
time_points = [0, 4, 8, 12, 16]
n_at_risk_no_c = []
n_at_risk_yes_c = []

for t in time_points:
    n_at_risk_no_c.append(int((df_c_no['followup_years'] >= t).sum()))
    n_at_risk_yes_c.append(int((df_c_yes['followup_years'] >= t).sum()))

y_header = -0.14
y_row1 = -0.22
y_row2 = -0.30
ax.text(-0.5, y_header, 'No. at risk', fontsize=9, fontweight='bold', ha='right',
        transform=ax.get_xaxis_transform(), clip_on=False)
ax.text(-0.5, y_row1, 'No/Low strain', fontsize=9, ha='right', color='#2166AC',
        transform=ax.get_xaxis_transform(), clip_on=False)
ax.text(-0.5, y_row2, 'High strain', fontsize=9, ha='right', color='#B2182B',
        transform=ax.get_xaxis_transform(), clip_on=False)

for i, t in enumerate(time_points):
    ax.text(t, y_row1, str(n_at_risk_no_c[i]), fontsize=9, ha='center', color='#2166AC',
            transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text(t, y_row2, str(n_at_risk_yes_c[i]), fontsize=9, ha='center', color='#B2182B',
            transform=ax.get_xaxis_transform(), clip_on=False)

for fmt in ['pdf', 'png']:
    plt.savefig(FIGURES_DIR / f'eFigure4_KM_Cardiac_v5.{fmt}',
                dpi=300 if fmt == 'png' else None, bbox_inches='tight')
print(f"  Saved eFigure 4 (N={len(df_cardiac)}, Log-rank {p_str_c})")
plt.close()

# ============================================================================
# eFIGURE 3: Age-Stratified KM Curves
# ============================================================================

print("\n" + "="*80)
print("eFigure 3: Age-Stratified Mortality Curves")
print("="*80)

fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)

age_in_km = df['age'].loc[df_km.index]

for idx, age_label in enumerate(['<65 years', '≥65 years']):
    ax = axes[idx]
    df_age = df_km[age_in_km < 65].copy() if idx == 0 else df_km[age_in_km >= 65].copy()

    df_age_no = df_age[df_age['fin_strain_binary'] == 0]
    df_age_yes = df_age[df_age['fin_strain_binary'] == 1]

    kmf_no = KaplanMeierFitter()
    kmf_yes = KaplanMeierFitter()

    kmf_no.fit(df_age_no['followup_years'], df_age_no['died'], label='No/Low Financial Strain')
    kmf_yes.fit(df_age_yes['followup_years'], df_age_yes['died'], label='High Financial Strain')

    kmf_no.plot_survival_function(ax=ax, color='#2166AC', linewidth=2, ci_show=True, ci_alpha=0.15)
    kmf_yes.plot_survival_function(ax=ax, color='#B2182B', linewidth=2, ci_show=True, ci_alpha=0.15)

    # Log-rank
    lr_age = logrank_test(df_age_no['followup_years'], df_age_yes['followup_years'],
                          df_age_no['died'], df_age_yes['died'])

    p_age = format_p(lr_age.p_value, prefix=True)

    ax.set_title(f'Age {age_label}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Years Since Baseline', fontsize=11)
    ax.set_ylabel('Survival Probability', fontsize=11)
    ax.set_xlim(0, 17)
    ax.set_ylim(0.2 if idx == 1 else 0.6, 1.0)
    ax.legend(loc='lower left', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add N and log-rank P in subtitle
    ax.text(0.5, 0.02, f'N = {len(df_age)}, Log-rank {p_age}',
            transform=ax.transAxes, fontsize=9, ha='center')

plt.tight_layout()

for fmt in ['pdf', 'png']:
    plt.savefig(FIGURES_DIR / f'eFigure3_Age_Stratified_v5.{fmt}',
                dpi=300 if fmt == 'png' else None, bbox_inches='tight')
print("  Saved eFigure 3")
plt.close()

# ============================================================================
# eFIGURE 2: Propensity Score Overlap
# ============================================================================

print("\n" + "="*80)
print("eFigure 2: Propensity Score Overlap")
print("="*80)

# Re-fit PS model (same specification as 01_primary_analysis.py STEP 6) for plotting
ps_vars = ['age', 'female', 'race_nh_black', 'race_hispanic', 'race_nh_other',
           'education_yrs', 'married_partnered', 'current_smoker', 'bmi',
           'baseline_hypertension', 'baseline_diabetes', 'baseline_heart', 'baseline_stroke',
           'asinh_income', 'asinh_wealth', 'srh_fairpoor']

ps_model_vars = ['fin_strain_binary'] + ps_vars
df_ps = df[ps_model_vars].dropna().copy()

X = df_ps[ps_vars].values
y = df_ps['fin_strain_binary'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

ps_model = LogisticRegression(max_iter=1000, random_state=42)
ps_model.fit(X_scaled, y)
df_ps['ps'] = ps_model.predict_proba(X_scaled)[:, 1]

ps_treated = df_ps[df_ps['fin_strain_binary'] == 1]['ps']
ps_control = df_ps[df_ps['fin_strain_binary'] == 0]['ps']

fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

bins = np.linspace(0, 1, 51)
ax.hist(ps_control, bins=bins, alpha=0.5, label=f'No/Low Financial Strain (n = {len(ps_control)})',
        color='#2166ac', edgecolor='white', linewidth=0.5, density=True)
ax.hist(ps_treated, bins=bins, alpha=0.5, label=f'High Financial Strain (n = {len(ps_treated)})',
        color='#b2182b', edgecolor='white', linewidth=0.5, density=True)

ax.set_xlabel('Propensity Score', fontsize=12)
ax.set_ylabel('Density', fontsize=12)
ax.set_title('', fontsize=13)
ax.legend(fontsize=10, frameon=True, loc='upper right')
ax.set_xlim(0, 0.7)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()

for fmt in ['pdf', 'png']:
    plt.savefig(FIGURES_DIR / f'eFigure_PS_overlap.{fmt}',
                dpi=300 if fmt == 'png' else None, bbox_inches='tight')
print(f"  Saved eFigure 2 (PS overlap)")
print(f"  PS range - Control: [{ps_control.min():.3f}, {ps_control.max():.3f}], "
      f"Treated: [{ps_treated.min():.3f}, {ps_treated.max():.3f}]")
plt.close()

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("FIGURES COMPLETE")
print("="*80)

print(f"""
Figures Generated:
  Figure 1: KM curves - all-cause mortality (N={len(df_km)})
  Figure 2: Forest plot - comprehensive results
  eFigure 4: KM curves - incident heart disease (N={len(df_cardiac)})
  eFigure 2: Propensity score overlap
  eFigure 3: Age-stratified mortality curves

All figures saved to: {FIGURES_DIR}

Notes:
  - Standardized P-value formatting throughout
  - Forest plot includes all primary and sensitivity analyses
  - All N's match analysis samples
""")
