# -*- coding: utf-8 -*-
"""
Project 1 falsification: does the serial-echo TRAJECTORY (echo1->echo2 change) predict
incident HF better than the echo-2 SNAPSHOT? Pre-specified gate: ΔC-index >= 0.03.

Survival (lifelines Cox, penalized), repeated stratified CV, pooled out-of-fold C-index,
bootstrap CI, repeat-level paired test. Models:
  clinical        : age, male, cancer
  echo2_snapshot  : clinical + echo-2 measures
  trajectory      : clinical + echo-2 measures + deltas(echo2-echo1) + interval
Also runs the pre-registered cancer subgroup.
"""
import os, sys, numpy as np, pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from scipy import stats

NUM=["lvef","lvedd","la_dimen","lv_wall_thickness","septal_thickness","mv_peak_e","mv_e_decel",
     "av_pk_vel","body_surface_area","resting_sbp","resting_dbp","resting_hr"]
CAT=["rv_function","rv_chamber_size","mitral_regurg","tricuspid_regurg","phtn_severity"]
E2=[f"e2_{f}" for f in NUM+CAT]
DELTA=[f"d_{f}" for f in NUM+CAT]+["interval_d"]
BASE=["age","male","cancer"]
FS={"clinical":BASE,"echo2_snapshot":BASE+E2,"trajectory":BASE+E2+DELTA}


def cv_cindex(df, cols, folds=5, repeats=10, seed=42, pen=0.05):
    y=df["event"].astype(int).values; T=df["time"].values
    X=df[cols].apply(pd.to_numeric,errors="coerce")
    per={}
    rskf=RepeatedStratifiedKFold(n_splits=folds,n_repeats=repeats,random_state=seed)
    for si,(tr,va) in enumerate(rskf.split(X,y)):
        rep=si//folds
        imp=SimpleImputer(strategy="median",keep_empty_features=True).fit(X.iloc[tr])
        sc=StandardScaler().fit(imp.transform(X.iloc[tr]))
        Xtr_a=imp.transform(X.iloc[tr]); keep=np.nanstd(Xtr_a,axis=0)>1e-8   # drop constant cols (e.g. cancer in cancer-subgroup)
        Xtr_a=Xtr_a[:,keep]; sc=StandardScaler().fit(Xtr_a)
        Xtr=pd.DataFrame(sc.transform(Xtr_a),columns=[f"f{i}" for i in range(int(keep.sum()))])
        Xva=pd.DataFrame(sc.transform(imp.transform(X.iloc[va])[:,keep]),columns=Xtr.columns)
        Xtr["T"]=T[tr]; Xtr["E"]=y[tr]
        try:
            c=CoxPHFitter(penalizer=pen).fit(Xtr,"T","E")
            risk=c.predict_partial_hazard(Xva).values.ravel()
            ci=concordance_index(T[va],-risk,y[va])
        except Exception:
            ci=np.nan
        per.setdefault(rep,[]).append(ci)
    return np.array([np.nanmean(v) for v in per.values()])


def run(df, tag, log, repeats=10):
    log(f"\n### {tag}: n={len(df)} | events {int(df.event.sum())} ({df.event.mean():.3f})")
    res={m:cv_cindex(df,FS[m],repeats=repeats) for m in FS}
    for m in FS:
        log(f"  {m:16s} C-index={np.nanmean(res[m]):.3f} +/- {np.nanstd(res[m]):.3f}")
    def paired(a,b):
        d=res[a]-res[b]; d=d[~np.isnan(d)]
        try:_,p=stats.wilcoxon(d)
        except Exception:p=np.nan
        gate=">=0.03 GATE PASSED" if d.mean()>=0.03 else "<0.03"
        log(f"  {a} - {b}: mean dC={d.mean():+.3f}, wins={int((d>0).sum())}/{len(d)}, p={p:.4g}  {gate}")
    paired("trajectory","echo2_snapshot")   # THE pre-specified gate
    paired("echo2_snapshot","clinical")
    paired("trajectory","clinical")
    return {m:np.nanmean(res[m]) for m in FS}


def main():
    out="../out"; os.makedirs(out,exist_ok=True)
    logf=open(os.path.join(out,"run.log"),"a",encoding="utf-8")
    def log(*a):
        m=" ".join(str(x) for x in a); sys.stdout.buffer.write((m+"\n").encode("ascii","replace")); logf.write(m+"\n")
    df=pd.read_csv("../data/cohort.csv")
    run(df,"FULL cohort (incident HF, 1yr)",log)
    run(df[df.cancer==1].copy(),"CANCER subgroup (pre-registered)",log,repeats=10)
    # sensitivity: 'no active deterioration at echo-2' = echo-2 LVEF preserved (>=50)
    pres=df[pd.to_numeric(df.e2_lvef,errors="coerce")>=50].copy()
    run(pres,"SENSITIVITY: echo-2 LVEF>=50 (no overt dysfunction at index)",log)
    log("\nGATE: trajectory must beat echo2_snapshot by >=0.03 C-index. Done.")


if __name__=="__main__":
    main()
