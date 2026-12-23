"""Unit 5: CART vs Random Forest vs Gradient Boosting.
Run from project root: python src/unit5_ensemble_learning.py
Uses 2001/2011 paired observations, with region-grouped validation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / 'data' / 'processed' / 'delhi_mumbai_2001_2011.csv'
OUT = ROOT / 'outputs' / 'unit5'
OUT.mkdir(parents=True, exist_ok=True)
LABELS = ['Low', 'Medium', 'High']
FEATURES = ['Population', 'Area_km2']

def make_models():
    return {
        'CART': DecisionTreeClassifier(max_depth=3, criterion='gini', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=3, random_state=42, n_jobs=1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=80, learning_rate=0.05, max_depth=2, random_state=42),
    }

def section(s):
    print('\n' + '='*72 + '\n' + s + '\n' + '='*72)

def save_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap='Blues', vmin=0)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('Actual class')
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center', color='white' if cm[i,j] > cm.max()/2 and cm.max()>0 else 'black')
    fig.colorbar(im, ax=ax, label='Regions/year observations')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

if not INPUT.exists():
    raise SystemExit(f'ERROR: Dataset not found: {INPUT}\nKeep your combined CSV inside data/processed/.')
df = pd.read_csv(INPUT)
required = ['City', 'Year', 'Region', 'Density_Class'] + FEATURES
missing = [c for c in required if c not in df.columns]
if missing:
    raise SystemExit(f'Missing columns: {missing}')
if df[required].isna().any().any():
    raise SystemExit('Missing data found in required columns; please clean dataset first.')
if not set(df['Density_Class']).issubset(set(LABELS)):
    raise SystemExit('Unexpected density classes in CSV.')
if df.duplicated(['City', 'Region', 'Year']).any():
    raise SystemExit('Duplicate city-region-year records found.')

X = df[FEATURES].astype(float)
y = df['Density_Class'].astype(str)
groups = df['City'].astype(str) + ' :: ' + df['Region'].astype(str)
logo = LeaveOneGroupOut()

section('UNIT 5 — COMBINING MODELS / ENSEMBLE CLASSIFICATION')
print('Dataset loaded:', INPUT.name)
print('Shape:', df.shape)
print('Years:', sorted(df.Year.unique().tolist()))
print('Unique regions:', groups.nunique())
print('Features:', ', '.join(FEATURES))
print('Target: Density_Class (Low / Medium / High)')
print('\nClass distribution:\n' + y.value_counts().reindex(LABELS, fill_value=0).to_string())
print('\nValidation: Leave-One-REGION-Out (both years held out together)')
print('Number of folds:', logo.get_n_splits(X, y, groups))

metrics_rows = []
prediction_table = df[['City', 'Year', 'Region', 'Population', 'Area_km2', 'Density_Class']].copy()
models = make_models()
for name in models:
    section(name.upper() + ' — GROUPED CROSS-VALIDATION RESULTS')
    preds = np.empty(len(df), dtype=object)
    for train_idx, test_idx in logo.split(X, y, groups):
        model = make_models()[name]
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds[test_idx] = model.predict(X.iloc[test_idx])
    acc = accuracy_score(y, preds)
    bal = balanced_accuracy_score(y, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(y, preds, average='weighted', zero_division=0)
    cm = confusion_matrix(y, preds, labels=LABELS)
    print(f'Accuracy          : {acc:.4f} ({acc*100:.2f}%)')
    print(f'Balanced accuracy : {bal:.4f} ({bal*100:.2f}%)')
    print(f'Weighted precision: {precision:.4f}')
    print(f'Weighted recall   : {recall:.4f}')
    print(f'Weighted F1       : {f1:.4f}')
    print(f'Correct predictions: {sum(y.to_numpy()==preds)}/{len(y)}')
    print('\nConfusion matrix (rows=actual, columns=predicted):')
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())
    print('\nClassification report:')
    print(classification_report(y, preds, labels=LABELS, zero_division=0))
    slug = name.lower().replace(' ', '_')
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(OUT / f'{slug}_confusion_matrix.csv')
    save_cm(cm, f'{name} — Leave-One-Region-Out Confusion Matrix', OUT / f'{slug}_confusion_matrix.png')
    prediction_table[slug + '_prediction'] = preds
    metrics_rows.append({'Model':name,'Accuracy':acc,'Balanced_Accuracy':bal,'Weighted_Precision':precision,'Weighted_Recall':recall,'Weighted_F1':f1,'Correct':int(sum(y.to_numpy()==preds)),'Total':len(y)})
    # Feature importance is calculated from a separate model fitted on all observations.
    final_model = make_models()[name]
    final_model.fit(X, y)
    fi = pd.DataFrame({'Feature':FEATURES,'Importance':final_model.feature_importances_})
    print('Feature importance (refit on full dataset, descriptive only):')
    print(fi.to_string(index=False, float_format=lambda v:f'{v:.4f}'))
    fi.to_csv(OUT / f'{slug}_feature_importance.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(fi['Feature'], fi['Importance'])
    ax.set_ylim(0, 1)
    ax.set_ylabel('Normalized importance')
    ax.set_title(name + ' — Feature Importance')
    fig.tight_layout()
    fig.savefig(OUT / f'{slug}_feature_importance.png', dpi=200)
    plt.close(fig)
    if name == 'CART':
        fig, ax = plt.subplots(figsize=(16, 8))
        plot_tree(final_model, feature_names=FEATURES, class_names=list(final_model.classes_), filled=True, rounded=True, ax=ax, fontsize=9)
        ax.set_title('CART Decision Tree — Full Dataset (descriptive fit)')
        fig.tight_layout()
        fig.savefig(OUT / 'cart_decision_tree_full_dataset.png', dpi=200)
        plt.close(fig)

summary = pd.DataFrame(metrics_rows).sort_values('Accuracy', ascending=False)
summary.to_csv(OUT / 'model_comparison.csv', index=False)
prediction_table.to_csv(OUT / 'grouped_cv_predictions.csv', index=False)
section('FINAL MODEL COMPARISON')
print(summary.to_string(index=False, float_format=lambda v:f'{v:.4f}'))
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(summary['Model'], summary['Accuracy']*100)
ax.set_ylim(0, 100)
ax.set_ylabel('Accuracy (%)')
ax.set_title('Unit 5 — Leave-One-Region-Out Model Comparison')
for i, value in enumerate(summary['Accuracy']*100):
    ax.text(i, value+2, f'{value:.2f}%', ha='center')
fig.tight_layout()
fig.savefig(OUT / 'model_accuracy_comparison.png', dpi=200)
plt.close(fig)
section('UNIT 5 ANALYSIS COMPLETE')
print('Saved outputs to:', OUT)
for p in sorted(OUT.iterdir()):
    if p.is_file():
        print('✓', p.relative_to(ROOT))
print('\nNOTE: 22 observations represent only 11 unique regions.')
print('Predicted density class is derived from the same population and area inputs.')
print('Results are educational/exploratory, not validated urban forecasts.')
