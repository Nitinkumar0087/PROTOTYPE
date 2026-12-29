import argparse
import joblib
import numpy as np
import pandas as pd
import shap

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="outputs/authentication_threat_models.joblib")
    p.add_argument("--hour",type=int,required=True)
    p.add_argument("--device",required=True)
    p.add_argument("--country",required=True)
    p.add_argument("--failed",type=int,default=0)
    p.add_argument("--new-device",type=int,default=0)
    p.add_argument("--ip-change",type=int,default=0)
    p.add_argument("--geo-km",type=float,default=0)
    p.add_argument("--hours-since-last",type=float,default=24)
    p.add_argument("--account-age-days",type=int,default=365)
    a=p.parse_args()
    b=joblib.load(a.model)
    row=pd.DataFrame([{"login_hour":a.hour,"device_type":a.device,"country":a.country,
      "failed_attempts":a.failed,"new_device":a.new_device,"ip_change":a.ip_change,
      "geo_distance_from_last_login_km":a.geo_km,
      "hours_since_previous_login":a.hours_since_last,"account_age_days":a.account_age_days}])
    x=b["preprocessor"].transform(row)
    dense=x.toarray() if hasattr(x,"toarray") else x
    model=b["random_forest"]
    prob=float(model.predict_proba(x)[0,1])
    print("Prediction:", "SUSPICIOUS" if prob>=.5 else "NORMAL")
    print(f"Suspicious-class probability: {prob:.1%}")
    sv=shap.TreeExplainer(model).shap_values(dense)
    if isinstance(sv,list): values=np.asarray(sv[1] if len(sv)>1 else sv[0])[0]
    else:
        sv=np.asarray(sv)
        values=sv[0,:,1] if sv.ndim==3 else sv[0]
    names=b["preprocessor"].get_feature_names_out()
    print("\\nTop SHAP feature contributions (positive pushes toward suspicious):")
    for i in np.argsort(np.abs(values))[::-1][:5]:
        print(f"{names[i]}: {values[i]:+.4f}")
    print("\\nSHAP explains model contributions, not causation or proof of malicious activity.")
if __name__=="__main__": main()
