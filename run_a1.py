import json, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# Load data
bc = load_breast_cancer()
X = pd.DataFrame(bc.data, columns=bc.feature_names)
y = pd.Series(bc.target)  # 0 = malignant, 1 = benign (as per dataset)

# Create output directories
import os
os.makedirs('C:/Users/HP/.gemini/antigravity/scratch/ai-assignment/A1_Breast_Cancer/figures', exist_ok=True)

# EDA figures
plt.figure(figsize=(4,3))
sns.countplot(x=y)
plt.title('Class Distribution')
plt.xlabel('Class (0=malignant,1=benign)')
plt.tight_layout()
plt.savefig('C:/Users/HP/.gemini/antigravity/scratch/ai-assignment/A1_Breast_Cancer/figures/class_dist.png')
plt.close()

corr = X.corr()
plt.figure(figsize=(6,5))
sns.heatmap(corr, cmap='coolwarm', cbar=False)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('C:/Users/HP/.gemini/antigravity/scratch/ai-assignment/A1_Breast_Cancer/figures/corr_heatmap.png')
plt.close()

# Train‑test split (stratified 80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Pipelines
pipe_lr = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))])
pipe_svc = Pipeline([('scaler', StandardScaler()), ('clf', SVC(kernel='rbf', probability=True, class_weight='balanced'))])
pipe_rf = Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(class_weight='balanced', n_estimators=200, random_state=42))])

# Fit baseline models
pipe_lr.fit(X_train, y_train)
pipe_svc.fit(X_train, y_train)
pipe_rf.fit(X_train, y_train)

# Hyper‑parameter tuning (5‑fold CV)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
param_grid_svc = {'clf__C': [0.1, 1, 10], 'clf__gamma': [0.001, 0.01, 0.1]}
param_grid_rf = {'clf__max_depth': [5, 10, None], 'clf__min_samples_split':[2,5,10]}

gs_svc = GridSearchCV(pipe_svc, param_grid_svc, cv=cv, scoring='roc_auc', n_jobs=1)
gs_svc.fit(X_train, y_train)

gs_rf = GridSearchCV(pipe_rf, param_grid_rf, cv=cv, scoring='roc_auc', n_jobs=1)
gs_rf.fit(X_train, y_train)

# Assemble models dict
models = {
    'Logistic Regression': pipe_lr,
    'SVC (best)': gs_svc.best_estimator_,
    'Random Forest (best)': gs_rf.best_estimator_
}

results = {}
for name, model in models.items():
    prob = model.predict_proba(X_test)[:,1]
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    # malignant is class 0 => set pos_label=0 for precision/recall/f1
    prec = precision_score(y_test, pred, pos_label=0)
    rec = recall_score(y_test, pred, pos_label=0)
    f1 = f1_score(y_test, pred, pos_label=0)
    roc = roc_auc_score(y_test, prob)
    cm = confusion_matrix(y_test, pred).tolist()
    results[name] = {
        'accuracy': acc,
        'precision_malignant': prec,
        'recall_malignant': rec,
        'f1_malignant': f1,
        'roc_auc': roc,
        'confusion_matrix': cm
    }

# Threshold study on the model with highest ROC AUC
def threshold_for_recall(model, X_test, y_test, target_recall=0.95):
    probs = model.predict_proba(X_test)[:,1]
    thresholds = np.arange(0.0, 1.001, 0.001)
    for thr in thresholds:
        pred = (probs >= thr).astype(int)
        # malignant (0) is positive for recall, so invert
        pred_malign = (pred == 0).astype(int)
        true_malign = (y_test == 0).astype(int)
        tp = np.sum((pred_malign==1) & (true_malign==1))
        fn = np.sum((pred_malign==0) & (true_malign==1))
        if tp + fn == 0:
            rec = 0.0
        else:
            rec = tp / (tp + fn)
        if rec >= target_recall:
            # compute precision at this threshold
            fp = np.sum((pred_malign==1) & (true_malign==0))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            return thr, rec, prec
    return None, None, None

best_name = max(results, key=lambda k: results[k]['roc_auc'])
best_model = models[best_name]
thr, rec, prec = threshold_for_recall(best_model, X_test, y_test, 0.95)
threshold_info = {'selected_threshold': thr, 'recall_at_threshold': rec, 'precision_at_threshold': prec, 'best_model': best_name}

output = {'results': results, 'threshold_info': threshold_info}
print(json.dumps(output, indent=2))
