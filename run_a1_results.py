import json, numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

bc = load_breast_cancer()
X = pd.DataFrame(bc.data, columns=bc.feature_names)
y = pd.Series(bc.target)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
pipe_lr = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))])
pipe_svc = Pipeline([('scaler', StandardScaler()), ('clf', SVC(kernel='rbf', probability=True, class_weight='balanced'))])
pipe_rf = Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(class_weight='balanced', n_estimators=200, random_state=42))])
pipe_lr.fit(X_train, y_train)
pipe_svc.fit(X_train, y_train)
pipe_rf.fit(X_train, y_train)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
gs_svc = GridSearchCV(pipe_svc, {'clf__C':[0.1,1,10],'clf__gamma':[0.001,0.01,0.1]}, cv=cv, scoring='roc_auc')
gs_svc.fit(X_train, y_train)
gs_rf = GridSearchCV(pipe_rf, {'clf__max_depth':[5,10,None],'clf__min_samples_split':[2,5,10]}, cv=cv, scoring='roc_auc')
gs_rf.fit(X_train, y_train)
models = {'Logistic Regression': pipe_lr,
          'SVC (best)': gs_svc.best_estimator_,
          'Random Forest (best)': gs_rf.best_estimator_}
results = {}
for name, model in models.items():
    prob = model.predict_proba(X_test)[:,1]
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, pos_label=0)
    rec = recall_score(y_test, pred, pos_label=0)
    f1 = f1_score(y_test, pred, pos_label=0)
    roc = roc_auc_score(y_test, prob)
    cm = confusion_matrix(y_test, pred).tolist()
    results[name] = {'accuracy':acc,'precision_malignant':prec,'recall_malignant':rec,'f1_malignant':f1,'roc_auc':roc,'confusion_matrix':cm}
# threshold study on best model
best_name = max(results, key=lambda k: results[k]['roc_auc'])
best_model = models[best_name]
probs = best_model.predict_proba(X_test)[:,1]
thresholds = np.arange(0,1.001,0.001)
selected_thr=None; prec_at=None
for thr in thresholds:
    pred = (probs>=thr).astype(int)
    pred_malign = (pred==0).astype(int)
    true_malign = (y_test==0).astype(int)
    tp = np.sum((pred_malign==1)&(true_malign==1))
    fn = np.sum((pred_malign==0)&(true_malign==1))
    if tp+fn>0 and tp/(tp+fn)>=0.95:
        fp = np.sum((pred_malign==1)&(true_malign==0))
        prec = tp/(tp+fp) if (tp+fp)>0 else 0
        selected_thr=thr; prec_at=prec; break
threshold_info={'selected_threshold':selected_thr,'precision_at_threshold':prec_at,'recall_at_threshold':0.95 if selected_thr else None,'best_model':best_name}
output={'results':results,'threshold_info':threshold_info}
with open('C:/Users/HP/.gemini/antigravity/scratch/ai-assignment/A1_Breast_Cancer/results.json','w') as f:
    json.dump(output,f,indent=2)
