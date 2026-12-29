import argparse
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUM = ["login_hour","failed_attempts","new_device","ip_change",
       "geo_distance_from_last_login_km","hours_since_previous_login","account_age_days"]
CAT = ["device_type","country"]
FEATURES = NUM + CAT
TARGET = "is_suspicious"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="synthetic_authentication_login_500.csv")
    p.add_argument("--out", default="outputs")
    args = p.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)
    df = pd.read_csv(args.csv)
    X, y = df[FEATURES], df[TARGET].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    prep = ColumnTransformer([
        ("num", Pipeline([("impute",SimpleImputer(strategy="median"))]), NUM),
        ("cat", Pipeline([("impute",SimpleImputer(strategy="most_frequent")),
                          ("onehot",OneHotEncoder(handle_unknown="ignore"))]), CAT)
    ])
    A = prep.fit_transform(Xtr)
    B = prep.transform(Xte)
    names = prep.get_feature_names_out()
    rf = RandomForestClassifier(n_estimators=300,max_depth=5,min_samples_leaf=2,
                                class_weight="balanced",random_state=42,n_jobs=-1)
    rf.fit(A,ytr)
    pred = rf.predict(B); prob = rf.predict_proba(B)[:,1]
    print("RANDOM FOREST TEST RESULTS")
    print(classification_report(yte,pred,target_names=["Normal","Suspicious"],zero_division=0))
    print("Confusion matrix [[TN,FP],[FN,TP]]:")
    print(confusion_matrix(yte,pred))
    print("PR-AUC:", round(average_precision_score(yte,prob),4))

    iso = IsolationForest(n_estimators=200,contamination=.10,random_state=42)
    normal_A = prep.transform(Xtr.loc[ytr == 0])
    iso.fit(normal_A)
    ipred = (iso.predict(B) == -1).astype(int)
    print("\\nISOLATION FOREST TEST RESULTS")
    print(classification_report(yte,ipred,target_names=["Normal","Suspicious"],zero_division=0))
    print("Confusion matrix [[TN,FP],[FN,TP]]:")
    print(confusion_matrix(yte,ipred))

    dense = B.toarray() if hasattr(B,"toarray") else B
    explainer = shap.TreeExplainer(rf)
    sv = explainer.shap_values(dense)
    if isinstance(sv,list): sv = sv[1] if len(sv)>1 else sv[0]
    else:
        sv = np.asarray(sv)
        if sv.ndim == 3: sv = sv[:,:,1]
    plt.figure()
    shap.summary_plot(sv,dense,feature_names=names,show=False)
    plt.tight_layout()
    plt.savefig(out/"shap_summary.png",dpi=160,bbox_inches="tight")
    plt.close()
    contributions = np.asarray(sv[0]).ravel()
    print("\\nExample SHAP explanation for first test row:")
    print("Actual:", "Suspicious" if int(yte.iloc[0]) else "Normal")
    print("Predicted:", "Suspicious" if int(pred[0]) else "Normal")
    for k in np.argsort(np.abs(contributions))[::-1][:5]:
        print(f"{names[k]}: {contributions[k]:+.4f}")
    joblib.dump({"preprocessor":prep,"random_forest":rf,"isolation_forest":iso,
                 "features":FEATURES},out/"authentication_threat_models.joblib")
    (out/"evaluation_summary.json").write_text(json.dumps({
        "records":len(df),"normal":int((y==0).sum()),"suspicious":int((y==1).sum()),
        "warning":"Synthetic rule-generated dataset; not real-world validation."
    },indent=2))
    print(f"Saved model and SHAP plot in {out.resolve()}")
if __name__ == "__main__": main()
