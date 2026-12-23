"""Three additional Unit 5 graphs. Run: python src/unit5_additional_graphs.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import LeaveOneGroupOut, GroupShuffleSplit
from sklearn.metrics import roc_curve, auc, accuracy_score, log_loss
from sklearn.preprocessing import label_binarize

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

def aligned_probabilities(model, x):
    raw = model.predict_proba(x)
    out = np.zeros((len(x), len(LABELS)))
    for i, label in enumerate(LABELS):
        if label in model.classes_:
            out[:, i] = raw[:, list(model.classes_).index(label)]
    return out

if not INPUT.exists():
    raise SystemExit(f'Dataset missing: {INPUT}')
df = pd.read_csv(INPUT)
required = ['City', 'Year', 'Region', 'Density_Class'] + FEATURES
if any(c not in df.columns for c in required):
    raise SystemExit('CSV must contain: ' + ', '.join(required))
if df[required].isnull().any().any() or df.duplicated(['City', 'Year', 'Region']).any():
    raise SystemExit('Dataset has missing values or duplicate region-year rows')
if set(df.Density_Class) != set(LABELS):
    raise SystemExit('Expected all three density classes: Low, Medium, High')
X = df[FEATURES].astype(float)
y = df['Density_Class'].astype(str).to_numpy()
groups = (df.City.astype(str) + ' :: ' + df.Region.astype(str)).to_numpy()
logo = LeaveOneGroupOut()
print('='*60)
print('UNIT 5 — THREE ADDITIONAL GRAPHS')
print('='*60)
print('Dataset:', INPUT.name, '| Rows:', len(df), '| Regions:', len(np.unique(groups)))

# 1. ROC: out-of-fold probabilities, macro-average one-vs-rest.
fig, ax = plt.subplots(figsize=(8, 6))
roc_rows = []
y_binary = label_binarize(y, classes=LABELS)
for name in make_models():
    probs = np.zeros((len(y), 3))
    for tr, te in logo.split(X, y, groups):
        model = make_models()[name]
        model.fit(X.iloc[tr], y[tr])
        probs[te] = aligned_probabilities(model, X.iloc[te])
    # Macro-average ROC: interpolate each class ROC on a common FPR grid.
    fpr_grid = np.linspace(0, 1, 501)
    tprs = []
    for k in range(3):
        fpr, tpr, _ = roc_curve(y_binary[:, k], probs[:, k])
        tprs.append(np.interp(fpr_grid, fpr, tpr))
    macro_tpr = np.mean(tprs, axis=0)
    score = auc(fpr_grid, macro_tpr)
    ax.plot(fpr_grid, macro_tpr, linewidth=2, label=f'{name} (macro AUC={score:.3f})')
    roc_rows.append({'Model':name, 'Macro_OVR_AUC':score})
    print(f'ROC — {name}: macro OvR AUC = {score:.4f}')
ax.plot([0,1],[0,1],'k--',alpha=.55,label='Chance reference')
ax.set(xlabel='False Positive Rate', ylabel='True Positive Rate', title='Unit 5 — Cross-Validated Multiclass ROC (Macro OvR)', xlim=(0,1), ylim=(0,1.03))
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(OUT/'additional_1_roc_auc.png',dpi=200)
plt.close(fig)
pd.DataFrame(roc_rows).to_csv(OUT/'additional_roc_auc_scores.csv',index=False)

# 2. Learning curve: vary number of distinct training regions, test on held-out regions.
# All samples from a region stay together. Small dataset => noisy results.
train_sizes = [4, 5, 6, 7, 8]
repeats = 12
rng = np.random.RandomState(42)
unique_groups = np.unique(groups)
rows = []
for name in make_models():
    for n_regions in train_sizes:
        tr_scores, val_scores = [], []
        for repeat in range(repeats):
            # Choose 2 regions for validation and n_regions from the other 9 for training.
            order = rng.permutation(unique_groups)
            val_groups = order[:2]
            training_groups = order[2:2+n_regions]
            tr = np.flatnonzero(np.isin(groups, training_groups))
            te = np.flatnonzero(np.isin(groups, val_groups))
            if len(np.unique(y[tr])) < 3:
                continue
            model = make_models()[name]
            model.fit(X.iloc[tr], y[tr])
            tr_scores.append(accuracy_score(y[tr], model.predict(X.iloc[tr])))
            val_scores.append(accuracy_score(y[te], model.predict(X.iloc[te])))
        if tr_scores:
            rows.append({'Model':name, 'Training_Regions':n_regions,
                         'Mean_Training_Accuracy':np.mean(tr_scores),
                         'Mean_Validation_Accuracy':np.mean(val_scores),
                         'Std_Validation_Accuracy':np.std(val_scores),
                         'Repeats_Used':len(tr_scores)})
learning = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(9,6))
for name in make_models():
    part = learning[learning.Model == name]
    ax.plot(part.Training_Regions,part.Mean_Validation_Accuracy*100,marker='o',linewidth=2,label=f'{name} validation')
    ax.plot(part.Training_Regions,part.Mean_Training_Accuracy*100,linestyle='--',alpha=.6,label=f'{name} training')
ax.set(xlabel='Number of distinct training regions',ylabel='Mean accuracy (%)',title='Unit 5 — Group-Held-Out Learning Curves',ylim=(0,105),xticks=train_sizes)
ax.legend(fontsize=8,ncol=2)
fig.tight_layout()
fig.savefig(OUT/'additional_2_learning_curves.png',dpi=200)
plt.close(fig)
learning.to_csv(OUT/'additional_learning_curve_scores.csv',index=False)
print('\nLearning curves: grouped training and held-out-region accuracy calculated.')

# 3. Gradient boosting log loss over iterations, grouped holdout.
# Pick a reproducible 8-region train / 3-region validation split containing all classes.
chosen = None
for seed in range(100):
    splitter = GroupShuffleSplit(n_splits=1,test_size=3/len(unique_groups),random_state=seed)
    tr, te = next(splitter.split(X,y,groups))
    if set(y[tr]) == set(LABELS) and set(y[te]) == set(LABELS):
        chosen = (tr,te,seed)
        break
if chosen is None:
    raise SystemExit('Unable to construct a grouped train/validation split containing all classes')
tr,te,seed = chosen
model = make_models()['Gradient Boosting']
model.fit(X.iloc[tr],y[tr])
loss_rows = []
for iteration,(p_tr,p_te) in enumerate(zip(model.staged_predict_proba(X.iloc[tr]),model.staged_predict_proba(X.iloc[te])),start=1):
    loss_rows.append({'Iteration':iteration,
                      'Train_Log_Loss':log_loss(y[tr],p_tr,labels=model.classes_),
                      'Validation_Log_Loss':log_loss(y[te],p_te,labels=model.classes_)})
loss_df = pd.DataFrame(loss_rows)
fig, ax = plt.subplots(figsize=(9,6))
ax.plot(loss_df.Iteration,loss_df.Train_Log_Loss,label='Training log loss',linewidth=2)
ax.plot(loss_df.Iteration,loss_df.Validation_Log_Loss,label='Held-out-region validation log loss',linewidth=2)
ax.set(xlabel='Boosting iteration (number of trees)',ylabel='Multiclass log loss (lower is better)',title='Unit 5 — Gradient Boosting Loss Curve')
ax.legend()
fig.tight_layout()
fig.savefig(OUT/'additional_3_boosting_loss.png',dpi=200)
plt.close(fig)
loss_df.to_csv(OUT/'additional_boosting_loss.csv',index=False)
best = loss_df.loc[loss_df.Validation_Log_Loss.idxmin()]
print(f'Boosting loss: grouped split seed={seed}, training rows={len(tr)}, validation rows={len(te)}')
print(f'Final train log loss: {loss_df.Train_Log_Loss.iloc[-1]:.4f}')
print(f'Final validation log loss: {loss_df.Validation_Log_Loss.iloc[-1]:.4f}')
print(f'Lowest validation log loss: {best.Validation_Log_Loss:.4f} at iteration {int(best.Iteration)}')
print('\nGRAPHS SAVED:')
for fn in ['additional_1_roc_auc.png','additional_2_learning_curves.png','additional_3_boosting_loss.png']:
    print('✓ outputs/unit5/'+fn)
print('CSV tables saved alongside graphs. Existing Unit 5 files untouched.')
