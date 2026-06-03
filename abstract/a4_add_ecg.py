# -*- coding: utf-8 -*-
"""
AHA abstract, ITEM 4: does adding the patient's structured ECG to the echo HF model help break 0.8?
For P1 HF-cohort patients with an ECG BEFORE the index echo (echo-2), take the latest pre-index
ECG's structured features (same derivation as Project 2). Compare echo-only vs echo+ECG Cox for
1-yr incident HF: held-out 70/30 (seed 7) test C-index + paired bootstrap CI on the difference,
plus repeated-CV for stability. Honest if ECG does not help.
"""
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold

MM="E:/mimic-iv-ecg/machine_measurements.csv"
NUM=["lvef","lvedd","la_dimen","lv_wall_thickness","septal_thickness","mv_peak_e","mv_e_decel",
     "av_pk_vel","body_surface_area","resting_sbp","resting_dbp","resting_hr"]
CAT=["rv_function","rv_chamber_size","mitral_regurg","tricuspid_regurg","phtn_severity"]
ECHO_COLS=["age","male","cancer"]+[f"e2_{f}" for f in NUM+CAT]
ECGF=["hr","pr","qrs_dur","qt","qtc","p_dur","p_axis","qrs_axis","t_axis"]
ECG_COLS=[f"ecg_{f}" for f in ECGF]
PEN=0.05; NB=1000
def log(*a):
    m=" ".join(str(x) for x in a); print(m,flush=True)
    open("C:/Users/jeane/projects/echo_traj_hf/abstract/a4_addecg.log","a",encoding="utf-8").write(m+"\n")

def ecg_features():
    m=pd.read_csv(MM,usecols=["subject_id","ecg_time","rr_interval","p_onset","p_end",
                              "qrs_onset","qrs_end","t_end","p_axis","qrs_axis","t_axis"])
    m["ecg_time"]=pd.to_datetime(m.ecg_time,errors="coerce")
    rr=pd.to_numeric(m.rr_interval,errors="coerce")
    m["hr"]=60000.0/rr
    m["pr"]=pd.to_numeric(m.qrs_onset,errors="coerce")-pd.to_numeric(m.p_onset,errors="coerce")
    m["qrs_dur"]=pd.to_numeric(m.qrs_end,errors="coerce")-pd.to_numeric(m.qrs_onset,errors="coerce")
    m["qt"]=pd.to_numeric(m.t_end,errors="coerce")-pd.to_numeric(m.qrs_onset,errors="coerce")
    m["qtc"]=m["qt"]/np.sqrt(rr/1000.0)
    m["p_dur"]=pd.to_numeric(m.p_end,errors="coerce")-pd.to_numeric(m.p_onset,errors="coerce")
    for c in ["p_axis","qrs_axis","t_axis"]: m[c]=pd.to_numeric(m[c],errors="coerce")
    return m.dropna(subset=["ecg_time"])[["subject_id","ecg_time"]+ECGF]

def fit_cox(tr,cols,pen=PEN):
    imp=SimpleImputer(strategy="median",keep_empty_features=True).fit(tr[cols])
    A=imp.transform(tr[cols]); keep=np.nanstd(A,axis=0)>1e-8; A=A[:,keep]
    sc=StandardScaler().fit(A); nm=[f"f{i}" for i in range(int(keep.sum()))]
    d=pd.DataFrame(sc.transform(A),columns=nm); d["T"]=tr["time"].values; d["E"]=tr["event"].values
    return CoxPHFitter(penalizer=pen).fit(d,"T","E"),imp,sc,keep,nm
def risk(mdl,df,cols):
    cph,imp,sc,keep,nm=mdl; A=sc.transform(imp.transform(df[cols])[:,keep])
    return cph.predict_partial_hazard(pd.DataFrame(A,columns=nm)).values.ravel()

def main():
    C=pd.read_csv("C:/Users/jeane/projects/echo_traj_hf/data/cohort.csv",parse_dates=["echo2_time"])
    for c in ECHO_COLS: C[c]=pd.to_numeric(C[c],errors="coerce")
    log("="*78); log("PROJECT 1  ITEM 4: add structured ECG (pre-index) to the echo HF model")
    ecg=ecg_features().sort_values("ecg_time")
    Cs=C.sort_values("echo2_time")
    merged=pd.merge_asof(Cs,ecg,by="subject_id",left_on="echo2_time",right_on="ecg_time",
                         direction="backward",allow_exact_matches=False)
    merged=merged.rename(columns={f:f"ecg_{f}" for f in ECGF})
    merged["ecg_gap_d"]=(merged["echo2_time"]-merged["ecg_time"]).dt.total_seconds()/86400
    merged=merged.replace([np.inf,-np.inf],np.nan)   # hr=60000/rr, qtc can be inf -> NaN for imputer
    sub=merged[merged["ecg_hr"].notna()].copy()
    log(f"  P1 cohort n={len(C)} | with a pre-index ECG (hr present) = {len(sub)} "
        f"({len(sub)/len(C)*100:.1f}%) | events={int(sub.event.sum())} ({sub.event.mean()*100:.2f}%)")
    log(f"  ECG->echo gap (days before index): median {sub.ecg_gap_d.median():.0f} "
        f"(IQR {sub.ecg_gap_d.quantile(.25):.0f}-{sub.ecg_gap_d.quantile(.75):.0f})")

    rng=np.random.default_rng(7); subs=sub.subject_id.unique(); rng.shuffle(subs)
    test_ids=set(subs[:int(0.3*len(subs))])
    tr=sub[~sub.subject_id.isin(test_ids)].copy(); te=sub[sub.subject_id.isin(test_ids)].copy()
    log(f"  held-out 70/30: TRAIN n={len(tr)} (events {int(tr.event.sum())}) | "
        f"TEST n={len(te)} (events {int(te.event.sum())})")
    Tte=te.time.values; Ete=te.event.astype(int).values
    FS={"echo_only":ECHO_COLS,"echo+ecg":ECHO_COLS+ECG_COLS}
    rk={name:risk(fit_cox(tr,cols),te,cols) for name,cols in FS.items()}
    pt={name:concordance_index(Tte,-rk[name],Ete) for name in FS}
    rng2=np.random.default_rng(0); n=len(te); bC={name:[] for name in FS}; bD=[]
    for _ in range(NB):
        idx=rng2.integers(0,n,n)
        if Ete[idx].sum()<2: continue
        cs={name:concordance_index(Tte[idx],-rk[name][idx],Ete[idx]) for name in FS}
        for name in FS: bC[name].append(cs[name])
        bD.append(cs["echo+ecg"]-cs["echo_only"])
    ci=lambda b:(np.percentile(b,2.5),np.percentile(b,97.5))
    log("\n  HELD-OUT TEST C-index + 95% bootstrap CI (x{} on {} test pts, {} events):".format(NB,len(te),int(Ete.sum())))
    for name in FS:
        lo,hi=ci(bC[name]); log(f"    {name:10s} C={pt[name]:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    b=np.array(bD); lo,hi=ci(b)
    log(f"    d(echo+ecg - echo_only) = {pt['echo+ecg']-pt['echo_only']:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  (P(d>0)={(b>0).mean():.3f})")

    # repeated-CV stability on the subset
    log("\n  repeated 5-fold CV C-index on the ECG-subset (10 repeats):")
    y=sub.event.astype(int).values; T=sub.time.values
    for name,cols in FS.items():
        X=sub[cols].apply(pd.to_numeric,errors="coerce"); per={}
        rskf=RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=42)
        for si,(a,b2) in enumerate(rskf.split(X,y)):
            rep=si//5
            imp=SimpleImputer(strategy="median",keep_empty_features=True).fit(X.iloc[a])
            Aa=imp.transform(X.iloc[a]); keep=np.nanstd(Aa,axis=0)>1e-8; Aa=Aa[:,keep]
            sc=StandardScaler().fit(Aa); nm=[f"f{i}" for i in range(int(keep.sum()))]
            dtr=pd.DataFrame(sc.transform(Aa),columns=nm); dtr["T"]=T[a]; dtr["E"]=y[a]
            try:
                cph=CoxPHFitter(penalizer=PEN).fit(dtr,"T","E")
                rkk=cph.predict_partial_hazard(pd.DataFrame(sc.transform(imp.transform(X.iloc[b2])[:,keep]),columns=nm)).values.ravel()
                per.setdefault(rep,[]).append(concordance_index(T[b2],-rkk,y[b2]))
            except Exception: per.setdefault(rep,[]).append(np.nan)
        v=np.array([np.nanmean(x) for x in per.values()])
        log(f"    {name:10s} CV C={np.nanmean(v):.4f} +/- {np.nanstd(v):.4f}  (n={len(sub)}, events={int(y.sum())})")
    log("DONE a4.")

if __name__=="__main__": main()
