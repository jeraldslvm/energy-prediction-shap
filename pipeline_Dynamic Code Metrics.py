"""
Paper 1: Predicting Software Energy Consumption from Static and Dynamic Code Metrics
Full pipeline: Data Loading -> Cleaning -> EDA -> Feature Selection ->
               Regression Modeling (with GridSearch/RandomizedCV) -> SHAP Analysis
"""

import sqlite3
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from scipy.stats import spearmanr, pearsonr

from sklearn.model_selection import (train_test_split, KFold, cross_val_score,
                                     RandomizedSearchCV, GridSearchCV)
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import SelectFromModel, RFECV

import xgboost as xgb
import lightgbm as lgb
import shap
import warnings
import json
import os

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DB_PATH    = 'path_to_dataset'
TABLE      = 'analysis_results_clean'
FIG_DIR    = '/figures'
RES_DIR    = '/results'
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ─────────────────────────────────────────────
# SECTION 1: DATA LOADING
# ─────────────────────────────────────────────
print("=" * 70)
print("SECTION 1: DATA LOADING")
print("=" * 70)

conn = sqlite3.connect(DB_PATH)
df_raw = pd.read_sql(f'SELECT * FROM {TABLE}', conn)
conn.close()

print(f"Raw dataset shape: {df_raw.shape}")
print(f"Columns: {list(df_raw.columns)}")

# ─────────────────────────────────────────────
# SECTION 2: DATA CLEANING
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 2: DATA CLEANING")
print("=" * 70)

# Define feature groups
DYNAMIC_COLS = [
    'CPU_Percent', 'CPU_Times_user', 'CPU_Times_system', 'CPU_Times_idle',
    'CPU_Times_iowait', 'Virtual_Memory_used', 'Virtual_Memory_available',
    'Virtual_Memory_cached', 'Disk_Usage_used', 'Disk_Usage_free',
    'Network_IO_Counters_bytes_sent', 'Network_IO_Counters_bytes_recv'
]

STATIC_COLS = [
    'Cyclomatic_Complexity', 'loc', 'lloc', 'sloc', 'blank',
    'single_comments', 'multi', 'Maintainability_Index', 'Functions',
    'Classes', 'Imports', 'Comments', 'Assignments',
    'Controlflowstatements', 'token_count'
]

TARGET_COLS = ['cpu_energy', 'cpu_ram_used_energy', 'total_energy']

# Drop columns with too many nulls (Battery_Info which is 99%+ null)
df = df_raw.drop(columns=['Battery_Info_percent', 'Battery_Info_secsleft', 'File_Name'], errors='ignore')

# Convert all feature columns to numeric
all_feature_cols = DYNAMIC_COLS + STATIC_COLS
for col in all_feature_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

print(f"Shape after dropping battery/filename cols: {df.shape}")

# Handle negative CPU_Percent (measurement artifact — set to 0)
if 'CPU_Percent' in df.columns:
    neg_cpu = (df['CPU_Percent'] < 0).sum()
    print(f"Negative CPU_Percent values: {neg_cpu} -> clipped to 0")
    df['CPU_Percent'] = df['CPU_Percent'].clip(lower=0)

# Fill nulls in dynamic columns with median (system state variability)
for col in DYNAMIC_COLS:
    if col in df.columns:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"  Filled {null_count} nulls in '{col}' with median={median_val:.4f}")

# Static code metrics — no nulls found, but verify
for col in STATIC_COLS:
    if col in df.columns:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            print(f"  WARNING: {null_count} nulls in static col '{col}'")

# Remove extreme outliers in total_energy using IQR on log scale
log_energy = np.log1p(df['total_energy'])
Q1, Q3 = log_energy.quantile(0.25), log_energy.quantile(0.75)
IQR = Q3 - Q1
lower_fence = Q1 - 3.0 * IQR
upper_fence = Q3 + 3.0 * IQR
mask = (log_energy >= lower_fence) & (log_energy <= upper_fence)
n_removed = (~mask).sum()
df = df[mask].reset_index(drop=True)
print(f"\nOutlier removal (3×IQR on log scale): removed {n_removed} rows")
print(f"Final clean dataset shape: {df.shape}")

# Log-transform target (required: right-skewed distribution)
df['log_total_energy']       = np.log1p(df['total_energy'])
df['log_cpu_energy']         = np.log1p(df['cpu_energy'])
df['log_cpu_ram_used_energy'] = np.log1p(df['cpu_ram_used_energy'])

# Save clean dataset summary
clean_summary = {
    'n_rows': int(df.shape[0]),
    'n_features': len(DYNAMIC_COLS) + len(STATIC_COLS),
    'target_mean_joules': float(df['total_energy'].mean()),
    'target_median_joules': float(df['total_energy'].median()),
    'target_std_joules': float(df['total_energy'].std()),
    'target_min_joules': float(df['total_energy'].min()),
    'target_max_joules': float(df['total_energy'].max()),
}
with open(f'{RES_DIR}/clean_dataset_summary.json', 'w') as f:
    json.dump(clean_summary, f, indent=2)
print(f"\nClean dataset summary saved.")

# ─────────────────────────────────────────────
# SECTION 3: EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 3: EXPLORATORY DATA ANALYSIS")
print("=" * 70)

# --- 3.1 Target variable distribution (raw vs log) ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Figure 1: Distribution of Total Energy Consumption', fontsize=14, fontweight='bold')

axes[0].hist(df['total_energy'], bins=80, color='steelblue', edgecolor='white', alpha=0.85)
axes[0].set_xlabel('Total Energy (Joules)', fontsize=11)
axes[0].set_ylabel('Frequency', fontsize=11)
axes[0].set_title('(a) Raw Distribution', fontsize=11)
skew_raw = df['total_energy'].skew()
axes[0].text(0.65, 0.85, f'Skewness: {skew_raw:.2f}', transform=axes[0].transAxes,
             fontsize=10, bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

axes[1].hist(df['log_total_energy'], bins=80, color='darkorange', edgecolor='white', alpha=0.85)
axes[1].set_xlabel('log(1 + Total Energy)', fontsize=11)
axes[1].set_ylabel('Frequency', fontsize=11)
axes[1].set_title('(b) Log-Transformed Distribution', fontsize=11)
skew_log = df['log_total_energy'].skew()
axes[1].text(0.65, 0.85, f'Skewness: {skew_log:.2f}', transform=axes[1].transAxes,
             fontsize=10, bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig1_energy_distribution.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig1_energy_distribution.png")

# --- 3.2 Descriptive statistics table ---
feature_cols_present = [c for c in STATIC_COLS + DYNAMIC_COLS if c in df.columns]
desc_stats = df[feature_cols_present + ['total_energy']].describe().T
desc_stats['skewness'] = df[feature_cols_present + ['total_energy']].skew()
desc_stats['kurtosis'] = df[feature_cols_present + ['total_energy']].kurtosis()
desc_stats.to_csv(f'{RES_DIR}/descriptive_statistics.csv')
print("Saved: descriptive_statistics.csv")

# --- 3.3 Boxplots for static code metrics ---
static_cols_present = [c for c in STATIC_COLS if c in df.columns]
n_cols_plot = 5
n_rows_plot = (len(static_cols_present) + n_cols_plot - 1) // n_cols_plot
fig, axes = plt.subplots(n_rows_plot, n_cols_plot, figsize=(18, n_rows_plot * 3.5))
fig.suptitle('Figure 2: Distribution of Static Code Metrics', fontsize=14, fontweight='bold')
axes_flat = axes.flatten()
for i, col in enumerate(static_cols_present):
    axes_flat[i].boxplot(df[col].dropna(), patch_artist=True,
                         boxprops=dict(facecolor='lightblue', color='navy'),
                         medianprops=dict(color='red', linewidth=2))
    axes_flat[i].set_title(col.replace('_', '\n'), fontsize=8)
    axes_flat[i].set_ylabel('Value', fontsize=7)
for j in range(len(static_cols_present), len(axes_flat)):
    axes_flat[j].set_visible(False)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig2_static_metrics_boxplots.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig2_static_metrics_boxplots.png")

# --- 3.4 Correlation heatmap (full feature set vs target) ---
corr_cols = feature_cols_present + ['log_total_energy']
corr_df = df[corr_cols].copy()
corr_matrix = corr_df.corr(method='spearman')

fig, ax = plt.subplots(figsize=(18, 15))
mask = np.zeros_like(corr_matrix, dtype=bool)
mask[np.triu_indices_from(mask)] = True
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
            center=0, vmin=-1, vmax=1, ax=ax, annot_kws={'size': 7},
            linewidths=0.3, linecolor='gray')
ax.set_title('Figure 3: Spearman Correlation Matrix (Features + Log Energy)',
             fontsize=13, fontweight='bold', pad=15)
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig3_correlation_heatmap.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig3_correlation_heatmap.png")

# --- 3.5 Individual feature vs log_total_energy scatter (top correlated) ---
target_corr = corr_matrix['log_total_energy'].drop('log_total_energy').abs().sort_values(ascending=False)
top8_features = target_corr.head(8).index.tolist()
print(f"\nTop 8 features correlated with log_total_energy (Spearman):")
for feat in top8_features:
    r = corr_matrix.loc[feat, 'log_total_energy']
    print(f"  {feat}: r = {r:.4f}")

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
fig.suptitle('Figure 4: Top 8 Features vs Log(Total Energy)', fontsize=13, fontweight='bold')
axes_flat = axes.flatten()
for i, feat in enumerate(top8_features):
    axes_flat[i].scatter(df[feat], df['log_total_energy'], alpha=0.15,
                         color='steelblue', s=5, rasterized=True)
    r = corr_matrix.loc[feat, 'log_total_energy']
    axes_flat[i].set_xlabel(feat.replace('_', '\n'), fontsize=8)
    axes_flat[i].set_ylabel('log(Energy)' if i % 4 == 0 else '', fontsize=8)
    axes_flat[i].set_title(f'r = {r:.3f}', fontsize=9, color='darkred')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig4_feature_scatter.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig4_feature_scatter.png")

# Save correlation with target
target_corr_df = pd.DataFrame({
    'feature': target_corr.index,
    'spearman_abs': target_corr.values,
    'spearman_signed': [corr_matrix.loc[f, 'log_total_energy'] for f in target_corr.index]
})
target_corr_df.to_csv(f'{RES_DIR}/feature_target_correlations.csv', index=False)
print("Saved: feature_target_correlations.csv")

# ─────────────────────────────────────────────
# SECTION 4: FEATURE ENGINEERING & SELECTION
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 4: FEATURE ENGINEERING & SELECTION")
print("=" * 70)

# Prepare X and y
X = df[feature_cols_present].copy()
y = df['log_total_energy'].copy()

# Train/test split (80/20, stratified by energy quantile)
y_quantile = pd.qcut(y, q=5, labels=False, duplicates='drop')
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y_quantile
)
print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

# Scale features (use RobustScaler — handles outliers better)
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=X_test.columns)

# --- 4.1 RFECV Feature Selection (using ExtraTrees as base) ---
print("\nRunning RFECV feature selection...")
et_base = ExtraTreesRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
rfecv = RFECV(estimator=et_base, step=1, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
              scoring='r2', min_features_to_select=5, n_jobs=-1)
rfecv.fit(X_train_scaled, y_train)
rfecv_selected = X_train.columns[rfecv.support_].tolist()
print(f"RFECV selected {len(rfecv_selected)} features: {rfecv_selected}")

# RFECV plot
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(range(1, len(rfecv.cv_results_['mean_test_score']) + 1),
        rfecv.cv_results_['mean_test_score'], marker='o', color='steelblue', linewidth=2)
ax.fill_between(range(1, len(rfecv.cv_results_['mean_test_score']) + 1),
                np.array(rfecv.cv_results_['mean_test_score']) - np.array(rfecv.cv_results_['std_test_score']),
                np.array(rfecv.cv_results_['mean_test_score']) + np.array(rfecv.cv_results_['std_test_score']),
                alpha=0.2, color='steelblue')
ax.axvline(x=rfecv.n_features_, color='red', linestyle='--', label=f'Optimal: {rfecv.n_features_} features')
ax.set_xlabel('Number of Features', fontsize=11)
ax.set_ylabel('Cross-Validated R²', fontsize=11)
ax.set_title('Figure 5: RFECV Feature Selection', fontsize=13, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig5_rfecv.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig5_rfecv.png")

# --- 4.2 ExtraTrees Feature Importance (baseline ranking) ---
et_full = ExtraTreesRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
et_full.fit(X_train_scaled, y_train)
et_importances = pd.Series(et_full.feature_importances_, index=X_train.columns).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(12, 7))
colors = ['#2196F3' if f in rfecv_selected else '#BDBDBD' for f in et_importances.index]
bars = ax.barh(et_importances.index[::-1], et_importances.values[::-1], color=colors[::-1])
ax.set_xlabel('Feature Importance (ExtraTrees)', fontsize=11)
ax.set_title('Figure 6: ExtraTrees Feature Importance\n(Blue = selected by RFECV)', fontsize=12, fontweight='bold')
ax.axvline(x=0, color='black', linewidth=0.5)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig6_et_importance.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig6_et_importance.png")

# Save feature selection results
feature_selection_results = {
    'rfecv_n_features': int(rfecv.n_features_),
    'rfecv_selected_features': rfecv_selected,
    'et_importance_ranking': et_importances.to_dict()
}
with open(f'{RES_DIR}/feature_selection_results.json', 'w') as f:
    json.dump(feature_selection_results, f, indent=2)

# ─────────────────────────────────────────────
# SECTION 5: MODEL BUILDING WITH HYPERPARAMETER TUNING
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 5: MODEL BUILDING WITH HYPERPARAMETER TUNING")
print("=" * 70)

# Use RFECV-selected features for final modeling
X_train_sel = X_train_scaled[rfecv_selected]
X_test_sel  = X_test_scaled[rfecv_selected]

def evaluate_model(model, X_tr, y_tr, X_te, y_te, model_name):
    """Full evaluation: cross-val + test metrics"""
    cv = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    cv_r2   = cross_val_score(model, X_tr, y_tr, cv=cv, scoring='r2',
                               n_jobs=-1).mean()
    cv_rmse = np.sqrt(-cross_val_score(model, X_tr, y_tr, cv=cv,
                                        scoring='neg_mean_squared_error',
                                        n_jobs=-1).mean())
    model.fit(X_tr, y_tr)
    y_pred  = model.predict(X_te)
    r2      = r2_score(y_te, y_pred)
    rmse    = np.sqrt(mean_squared_error(y_te, y_pred))
    mae     = mean_absolute_error(y_te, y_pred)
    mape    = np.mean(np.abs((y_te - y_pred) / (y_te + 1e-10))) * 100
    print(f"\n  {model_name}:")
    print(f"    CV R²={cv_r2:.4f}  |  Test R²={r2:.4f}  |  RMSE={rmse:.4f}  |  MAE={mae:.4f}  |  MAPE={mape:.2f}%")
    return {'model_name': model_name, 'cv_r2': cv_r2, 'test_r2': r2,
            'rmse': rmse, 'mae': mae, 'mape': mape, 'y_pred': y_pred}

all_results = []

# ── 5.1 Baseline Models ──
print("\n--- Baseline Models ---")
lr  = LinearRegression()
rid = Ridge(alpha=1.0)
las = Lasso(alpha=0.001)
eln = ElasticNet(alpha=0.001, l1_ratio=0.5)
for m, name in [(lr, 'Linear Regression'), (rid, 'Ridge'), (las, 'Lasso'), (eln, 'ElasticNet')]:
    res = evaluate_model(m, X_train_sel.values, y_train.values,
                         X_test_sel.values, y_test.values, name)
    all_results.append(res)

# ── 5.2 Random Forest — RandomizedSearchCV ──
print("\n--- Random Forest (RandomizedSearchCV) ---")
rf_param_dist = {
    'n_estimators':      [100, 200, 300, 500],
    'max_depth':         [None, 10, 20, 30, 40],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf':  [1, 2, 4],
    'max_features':      ['sqrt', 'log2', 0.5, 0.8],
    'bootstrap':         [True, False]
}
rf_random = RandomizedSearchCV(
    RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
    param_distributions=rf_param_dist,
    n_iter=40, cv=5, scoring='r2',
    random_state=RANDOM_STATE, n_jobs=-1, verbose=0
)
rf_random.fit(X_train_sel, y_train)
print(f"  Best RF params: {rf_random.best_params_}")
print(f"  Best CV R²: {rf_random.best_score_:.4f}")
res = evaluate_model(rf_random.best_estimator_, X_train_sel.values, y_train.values,
                     X_test_sel.values, y_test.values, 'Random Forest (Tuned)')
all_results.append(res)
best_rf_params = rf_random.best_params_

# ── 5.3 Gradient Boosting — RandomizedSearchCV ──
print("\n--- Gradient Boosting (RandomizedSearchCV) ---")
gb_param_dist = {
    'n_estimators':   [100, 200, 300],
    'learning_rate':  [0.01, 0.05, 0.1, 0.2],
    'max_depth':      [3, 4, 5, 6],
    'min_samples_split': [2, 5, 10],
    'subsample':      [0.7, 0.8, 0.9, 1.0],
    'max_features':   ['sqrt', 'log2', None]
}
gb_random = RandomizedSearchCV(
    GradientBoostingRegressor(random_state=RANDOM_STATE),
    param_distributions=gb_param_dist,
    n_iter=30, cv=5, scoring='r2',
    random_state=RANDOM_STATE, n_jobs=-1, verbose=0
)
gb_random.fit(X_train_sel, y_train)
print(f"  Best GB params: {gb_random.best_params_}")
print(f"  Best CV R²: {gb_random.best_score_:.4f}")
res = evaluate_model(gb_random.best_estimator_, X_train_sel.values, y_train.values,
                     X_test_sel.values, y_test.values, 'Gradient Boosting (Tuned)')
all_results.append(res)

# ── 5.4 XGBoost — RandomizedSearchCV then GridSearchCV refinement ──
print("\n--- XGBoost (RandomizedSearchCV + GridSearchCV refinement) ---")
xgb_param_dist = {
    'n_estimators':     [100, 200, 300, 500],
    'learning_rate':    [0.01, 0.05, 0.1, 0.2, 0.3],
    'max_depth':        [3, 4, 5, 6, 7, 8],
    'min_child_weight': [1, 3, 5, 7],
    'subsample':        [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'gamma':            [0, 0.1, 0.2, 0.5],
    'reg_alpha':        [0, 0.01, 0.1, 1.0],
    'reg_lambda':       [0.5, 1.0, 2.0, 5.0]
}
xgb_random = RandomizedSearchCV(
    xgb.XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
                     tree_method='hist'),
    param_distributions=xgb_param_dist,
    n_iter=50, cv=5, scoring='r2',
    random_state=RANDOM_STATE, n_jobs=-1, verbose=0
)
xgb_random.fit(X_train_sel, y_train)
print(f"  Best XGB (random) params: {xgb_random.best_params_}")
print(f"  Best CV R² (random): {xgb_random.best_score_:.4f}")

# GridSearchCV refinement around best random params
best_xgb = xgb_random.best_params_
xgb_grid_params = {
    'n_estimators':  [max(50, best_xgb['n_estimators']-100),
                      best_xgb['n_estimators'],
                      best_xgb['n_estimators']+100],
    'learning_rate': [max(0.001, best_xgb['learning_rate']-0.02),
                      best_xgb['learning_rate'],
                      best_xgb['learning_rate']+0.02],
    'max_depth':     [max(2, best_xgb['max_depth']-1),
                      best_xgb['max_depth'],
                      best_xgb['max_depth']+1],
}
xgb_grid = GridSearchCV(
    xgb.XGBRegressor(
        random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
        tree_method='hist',
        min_child_weight=best_xgb['min_child_weight'],
        subsample=best_xgb['subsample'],
        colsample_bytree=best_xgb['colsample_bytree'],
        gamma=best_xgb['gamma'],
        reg_alpha=best_xgb['reg_alpha'],
        reg_lambda=best_xgb['reg_lambda']
    ),
    param_grid=xgb_grid_params,
    cv=5, scoring='r2', n_jobs=-1, verbose=0
)
xgb_grid.fit(X_train_sel, y_train)
print(f"  Best XGB (grid refined) params: {xgb_grid.best_params_}")
print(f"  Best CV R² (grid): {xgb_grid.best_score_:.4f}")

res_xgb = evaluate_model(xgb_grid.best_estimator_, X_train_sel.values, y_train.values,
                          X_test_sel.values, y_test.values, 'XGBoost (Tuned)')
all_results.append(res_xgb)
best_xgb_model = xgb_grid.best_estimator_

# ── 5.5 LightGBM — RandomizedSearchCV then GridSearchCV ──
print("\n--- LightGBM (RandomizedSearchCV + GridSearchCV refinement) ---")
lgb_param_dist = {
    'n_estimators':     [100, 200, 300, 500],
    'learning_rate':    [0.01, 0.05, 0.1, 0.2],
    'num_leaves':       [15, 31, 63, 127],
    'max_depth':        [-1, 5, 7, 10, 15],
    'min_child_samples':[10, 20, 30, 50],
    'subsample':        [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'reg_alpha':        [0, 0.01, 0.1, 1.0],
    'reg_lambda':       [0, 0.01, 0.1, 1.0],
}
lgb_random = RandomizedSearchCV(
    lgb.LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
    param_distributions=lgb_param_dist,
    n_iter=50, cv=5, scoring='r2',
    random_state=RANDOM_STATE, n_jobs=-1, verbose=0
)
lgb_random.fit(X_train_sel, y_train)
print(f"  Best LGB (random) params: {lgb_random.best_params_}")
print(f"  Best CV R² (random): {lgb_random.best_score_:.4f}")

best_lgb = lgb_random.best_params_
lgb_grid_params = {
    'n_estimators': [max(50, best_lgb['n_estimators']-100),
                     best_lgb['n_estimators'],
                     best_lgb['n_estimators']+100],
    'learning_rate':[max(0.001, best_lgb['learning_rate']-0.02),
                     best_lgb['learning_rate'],
                     best_lgb['learning_rate']+0.02],
    'num_leaves':   [max(7, best_lgb['num_leaves']//2),
                     best_lgb['num_leaves'],
                     best_lgb['num_leaves']*2],
}
lgb_grid = GridSearchCV(
    lgb.LGBMRegressor(
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        max_depth=best_lgb['max_depth'],
        min_child_samples=best_lgb['min_child_samples'],
        subsample=best_lgb['subsample'],
        colsample_bytree=best_lgb['colsample_bytree'],
        reg_alpha=best_lgb['reg_alpha'],
        reg_lambda=best_lgb['reg_lambda']
    ),
    param_grid=lgb_grid_params,
    cv=5, scoring='r2', n_jobs=-1, verbose=0
)
lgb_grid.fit(X_train_sel, y_train)
print(f"  Best LGB (grid refined) params: {lgb_grid.best_params_}")
print(f"  Best CV R² (grid): {lgb_grid.best_score_:.4f}")

res_lgb = evaluate_model(lgb_grid.best_estimator_, X_train_sel.values, y_train.values,
                          X_test_sel.values, y_test.values, 'LightGBM (Tuned)')
all_results.append(res_lgb)
best_lgb_model = lgb_grid.best_estimator_

# ─────────────────────────────────────────────
# SECTION 6: MODEL COMPARISON & VISUALISATION
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 6: MODEL COMPARISON")
print("=" * 70)

results_df = pd.DataFrame([{k: v for k, v in r.items() if k != 'y_pred'}
                             for r in all_results])
results_df = results_df.sort_values('test_r2', ascending=False).reset_index(drop=True)
results_df.to_csv(f'{RES_DIR}/model_comparison.csv', index=False)
print("\nModel Comparison Table:")
print(results_df[['model_name','cv_r2','test_r2','rmse','mae','mape']].to_string(index=False))

# --- Bar chart comparison ---
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Figure 7: Model Performance Comparison', fontsize=14, fontweight='bold')
metrics_plot = [('test_r2', 'Test R²', 'steelblue'),
                ('rmse',    'RMSE',    'darkorange'),
                ('mae',     'MAE',     'seagreen')]
for ax, (metric, label, color) in zip(axes, metrics_plot):
    vals = results_df[metric]
    bars = ax.barh(results_df['model_name'], vals, color=color, alpha=0.8, edgecolor='white')
    ax.set_xlabel(label, fontsize=11)
    ax.set_title(label, fontsize=12)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + bar.get_width() * 0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', ha='left', fontsize=8)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig7_model_comparison.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig7_model_comparison.png")

# --- Actual vs Predicted for best model ---
best_model_name = results_df.iloc[0]['model_name']
best_result     = next(r for r in all_results if r['model_name'] == best_model_name)
y_pred_best     = best_result['y_pred']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f'Figure 8: Best Model ({best_model_name}) — Actual vs Predicted',
             fontsize=13, fontweight='bold')

axes[0].scatter(y_test, y_pred_best, alpha=0.25, s=10, color='steelblue', rasterized=True)
lims = [min(y_test.min(), y_pred_best.min()), max(y_test.max(), y_pred_best.max())]
axes[0].plot(lims, lims, 'r--', linewidth=2, label='Perfect fit')
axes[0].set_xlabel('Actual log(Energy)', fontsize=11)
axes[0].set_ylabel('Predicted log(Energy)', fontsize=11)
axes[0].set_title('(a) Actual vs Predicted', fontsize=11)
r2_val = results_df.iloc[0]['test_r2']
axes[0].text(0.05, 0.92, f'R² = {r2_val:.4f}', transform=axes[0].transAxes,
             fontsize=11, color='darkred', fontweight='bold')
axes[0].legend()

residuals = y_test.values - y_pred_best
axes[1].scatter(y_pred_best, residuals, alpha=0.25, s=10, color='darkorange', rasterized=True)
axes[1].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[1].set_xlabel('Predicted log(Energy)', fontsize=11)
axes[1].set_ylabel('Residuals', fontsize=11)
axes[1].set_title('(b) Residual Plot', fontsize=11)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig8_actual_vs_predicted.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig8_actual_vs_predicted.png")

# --- Residual distribution ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Figure 9: Residual Analysis', fontsize=13, fontweight='bold')
axes[0].hist(residuals, bins=60, color='steelblue', edgecolor='white', alpha=0.85)
axes[0].set_xlabel('Residual', fontsize=11)
axes[0].set_ylabel('Frequency', fontsize=11)
axes[0].set_title('(a) Residual Distribution', fontsize=11)
res_skew = pd.Series(residuals).skew()
axes[0].text(0.05, 0.92, f'Skewness: {res_skew:.3f}', transform=axes[0].transAxes, fontsize=10)

stats.probplot(residuals, dist='norm', plot=axes[1])
axes[1].set_title('(b) Q-Q Plot of Residuals', fontsize=11)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig9_residual_analysis.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig9_residual_analysis.png")

# ─────────────────────────────────────────────
# SECTION 7: SHAP EXPLAINABILITY ANALYSIS
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 7: SHAP EXPLAINABILITY ANALYSIS")
print("=" * 70)

# Determine best model object
if 'XGBoost' in best_model_name:
    shap_model = best_xgb_model
elif 'LightGBM' in best_model_name:
    shap_model = best_lgb_model
else:
    # Refit best model
    shap_model = best_xgb_model  # fallback

shap_model.fit(X_train_sel, y_train)

# Use TreeExplainer (fast for tree-based models)
explainer   = shap.TreeExplainer(shap_model)
shap_values = explainer.shap_values(X_test_sel)

# SHAP mean absolute values = feature importance ranking
shap_importance = pd.DataFrame({
    'feature': X_test_sel.columns,
    'mean_abs_shap': np.abs(shap_values).mean(axis=0)
}).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
shap_importance['rank'] = shap_importance.index + 1
shap_importance.to_csv(f'{RES_DIR}/shap_feature_ranking.csv', index=False)

print("\nSHAP Feature Importance Ranking:")
print(shap_importance.to_string(index=False))

# --- SHAP Summary Plot (beeswarm) ---
fig, ax = plt.subplots(figsize=(12, 8))
shap.summary_plot(shap_values, X_test_sel, show=False, plot_size=None,
                  color_bar_label='Feature Value')
plt.title('Figure 10: SHAP Summary Plot (Beeswarm)\nFeature Impact on log(Energy Prediction)',
          fontsize=12, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig10_shap_summary_beeswarm.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig10_shap_summary_beeswarm.png")

# --- SHAP Bar Plot (mean |SHAP|) ---
fig, ax = plt.subplots(figsize=(10, 7))
colors_shap = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(shap_importance)))
bars = ax.barh(shap_importance['feature'][::-1],
               shap_importance['mean_abs_shap'][::-1],
               color=colors_shap[::-1], edgecolor='white')
ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
ax.set_title('Figure 11: SHAP Feature Importance Ranking\n(Mean Absolute SHAP Value)',
             fontsize=12, fontweight='bold')
for bar, val in zip(bars, shap_importance['mean_abs_shap'][::-1]):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', ha='left', fontsize=9)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig11_shap_bar_ranking.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig11_shap_bar_ranking.png")

# --- SHAP Dependence Plots for top 4 features ---
top4 = shap_importance['feature'].head(4).tolist()
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Figure 12: SHAP Dependence Plots (Top 4 Features)',
             fontsize=13, fontweight='bold')
axes_flat = axes.flatten()
for i, feat in enumerate(top4):
    feat_idx = list(X_test_sel.columns).index(feat)
    shap.dependence_plot(feat_idx, shap_values, X_test_sel,
                         ax=axes_flat[i], show=False, dot_size=10,
                         alpha=0.4)
    axes_flat[i].set_title(f'{feat}', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig12_shap_dependence.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig12_shap_dependence.png")

# --- SHAP Waterfall for a single prediction (median energy sample) ---
median_idx = (y_test - y_test.median()).abs().argmin()
shap_exp   = shap.Explanation(
    values=shap_values[median_idx],
    base_values=explainer.expected_value,
    data=X_test_sel.iloc[median_idx].values,
    feature_names=list(X_test_sel.columns)
)
fig, ax = plt.subplots(figsize=(12, 6))
shap.waterfall_plot(shap_exp, show=False, max_display=15)
plt.title('Figure 13: SHAP Waterfall (Median Energy Sample)',
          fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig13_shap_waterfall.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig13_shap_waterfall.png")

# ─────────────────────────────────────────────
# SECTION 8: PERMUTATION IMPORTANCE
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 8: PERMUTATION IMPORTANCE VALIDATION")
print("=" * 70)

perm_imp = permutation_importance(shap_model, X_test_sel, y_test,
                                   n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1)
perm_df = pd.DataFrame({
    'feature': X_test_sel.columns,
    'perm_importance_mean': perm_imp.importances_mean,
    'perm_importance_std':  perm_imp.importances_std
}).sort_values('perm_importance_mean', ascending=False).reset_index(drop=True)
perm_df.to_csv(f'{RES_DIR}/permutation_importance.csv', index=False)

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(perm_df['feature'][::-1], perm_df['perm_importance_mean'][::-1],
        xerr=perm_df['perm_importance_std'][::-1],
        color='mediumseagreen', edgecolor='white', capsize=3, alpha=0.85)
ax.set_xlabel('Permutation Importance (Mean ± Std)', fontsize=11)
ax.set_title('Figure 14: Permutation Feature Importance\n(with standard deviation across 20 repeats)',
             fontsize=12, fontweight='bold')
ax.axvline(x=0, color='red', linestyle='--', linewidth=1.5)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig14_permutation_importance.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig14_permutation_importance.png")

# ─────────────────────────────────────────────
# SECTION 9: COMBINED FEATURE RANKING TABLE
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 9: CONSOLIDATED FEATURE RANKING")
print("=" * 70)

# Merge SHAP, Permutation, RFECV, ET importance into one table
ranking_df = shap_importance[['feature','mean_abs_shap']].copy()
ranking_df = ranking_df.merge(perm_df[['feature','perm_importance_mean']], on='feature', how='left')
ranking_df = ranking_df.merge(
    pd.DataFrame({'feature': X_train.columns, 'et_importance': et_full.feature_importances_}),
    on='feature', how='left'
)
ranking_df['rfecv_selected'] = ranking_df['feature'].isin(rfecv_selected)
corr_map = {row['feature']: row['spearman_signed'] for _, row in target_corr_df.iterrows()}
ranking_df['spearman_r'] = ranking_df['feature'].map(corr_map)

# Normalise each method 0-1 for combined score
for col in ['mean_abs_shap','perm_importance_mean','et_importance']:
    col_min = ranking_df[col].min()
    col_max = ranking_df[col].max()
    ranking_df[f'{col}_norm'] = (ranking_df[col] - col_min) / (col_max - col_min + 1e-12)

ranking_df['combined_score'] = (
    ranking_df['mean_abs_shap_norm'] * 0.5 +
    ranking_df['perm_importance_mean_norm'] * 0.3 +
    ranking_df['et_importance_norm'] * 0.2
)
ranking_df = ranking_df.sort_values('combined_score', ascending=False).reset_index(drop=True)
ranking_df['final_rank'] = ranking_df.index + 1
ranking_df.to_csv(f'{RES_DIR}/consolidated_feature_ranking.csv', index=False)

print("\nConsolidated Feature Ranking (weighted: SHAP 50%, Permutation 30%, ET 20%):")
print(ranking_df[['final_rank','feature','mean_abs_shap','perm_importance_mean',
                   'et_importance','spearman_r','rfecv_selected','combined_score']].to_string(index=False))

# Visualise consolidated ranking
fig, ax = plt.subplots(figsize=(12, 8))
cmap_colors = ['#1a237e' if r else '#90caf9' for r in ranking_df['rfecv_selected']]
bars = ax.barh(ranking_df['feature'][::-1], ranking_df['combined_score'][::-1],
               color=cmap_colors[::-1], edgecolor='white', alpha=0.9)
ax.set_xlabel('Combined Importance Score (SHAP 50% + Perm 30% + ET 20%)', fontsize=11)
ax.set_title('Figure 15: Consolidated Feature Importance Ranking\n(Dark = RFECV selected, Light = not selected)',
             fontsize=12, fontweight='bold')
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig15_consolidated_ranking.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig15_consolidated_ranking.png")

# ─────────────────────────────────────────────
# SECTION 10: CARBON FOOTPRINT CONVERSION
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 10: CARBON FOOTPRINT ESTIMATION")
print("=" * 70)

# Convert energy (Joules) to kWh then to kg CO2
# 1 kWh = 3,600,000 Joules; Emission factor = 0.85 kg CO2/kWh (from synopsis)
JOULES_PER_KWH   = 3_600_000
EMISSION_FACTOR  = 0.85  # kg CO2 per kWh

df['energy_kwh']  = df['total_energy'] / JOULES_PER_KWH
df['carbon_kg_co2'] = df['energy_kwh'] * EMISSION_FACTOR

print(f"Carbon footprint stats (kg CO2):")
print(df['carbon_kg_co2'].describe())

# Per-year extrapolation (assuming 1 execution = 1 run per day × 365)
df['carbon_annual_kg_co2'] = df['carbon_kg_co2'] * 365

# Save carbon estimates
carbon_summary = df[['total_energy','energy_kwh','carbon_kg_co2','carbon_annual_kg_co2']].describe().T
carbon_summary.to_csv(f'{RES_DIR}/carbon_footprint_summary.csv')
print("Saved: carbon_footprint_summary.csv")

# Carbon distribution plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Figure 16: Carbon Footprint Distribution', fontsize=13, fontweight='bold')
axes[0].hist(df['carbon_kg_co2'], bins=80, color='tomato', edgecolor='white', alpha=0.85)
axes[0].set_xlabel('Carbon Footprint (kg CO₂ per execution)', fontsize=11)
axes[0].set_ylabel('Frequency', fontsize=11)
axes[0].set_title('(a) Per-execution Carbon Footprint', fontsize=11)

axes[1].hist(np.log1p(df['carbon_annual_kg_co2']), bins=80, color='darkorchid', edgecolor='white', alpha=0.85)
axes[1].set_xlabel('log(Annual Carbon kg CO₂)', fontsize=11)
axes[1].set_ylabel('Frequency', fontsize=11)
axes[1].set_title('(b) Annualised Carbon Footprint (log)', fontsize=11)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig16_carbon_distribution.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved: fig16_carbon_distribution.png")

# ─────────────────────────────────────────────
# SECTION 11: FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 11: FINAL SUMMARY")
print("=" * 70)

best_row = results_df.iloc[0]
print(f"\nBest Model: {best_row['model_name']}")
print(f"  Test R²:  {best_row['test_r2']:.4f}")
print(f"  RMSE:     {best_row['rmse']:.4f}")
print(f"  MAE:      {best_row['mae']:.4f}")
print(f"  MAPE:     {best_row['mape']:.2f}%")

print(f"\nTop 5 Features (consolidated ranking):")
for _, row in ranking_df.head(5).iterrows():
    print(f"  Rank {int(row['final_rank'])}: {row['feature']}  (combined score = {row['combined_score']:.4f})")

print(f"\nDataset: {df.shape[0]} software modules, {len(feature_cols_present)} features")
print(f"RFECV optimal feature count: {rfecv.n_features_}")
print(f"\nAll figures saved to:  {FIG_DIR}")
print(f"All results saved to:  {RES_DIR}")
print("\nPaper 1 pipeline complete.")
