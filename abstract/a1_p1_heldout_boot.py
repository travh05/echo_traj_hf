# -*- coding: utf-8 -*-
"""
AHA abstract, Project 1 (echo -> 1-yr incident HF).
Items 1 (P1 bootstrap CI), 2 (cohort split), 6 (baseline C-indices).

70/30 PATIENT-LEVEL held-out split (seed 7, IDENTICAL to hardening.py so the held-out C-index
reproduces the previously reported value). Models locked on TRAIN, evaluated ONCE on TEST.
Bootstrap = resample TEST patients with replacement x1000, recompute C-index + paired deltas.
Also reports the repeated-5-fold-CV C-index (the currently-quoted 0.71 headline) for context.

Every line prints the exact number, n, and event count. No rounding away of detail.
"""
import sys, numpy as np, pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold

NUM=["lvef","lvedd","la_dimen","lv_wall_thickness","septal_thickness","mv_peak_e","mv_e_decel",
     "av_pk_vel","body_surface_area","resting_sbp","resting_dbp","resting_hr"]
CAT=["rv_function","rv_chamber_size","mitral_regurg","tricuspid_regurg","phtn_severity"]
E2=[f"e2_{f}" for f in NUM+CAT]
FS={"lvef_only":["e2_lvef"],
    "clinical_age_sex_cancer":["age","male","cancer"],
    "echo_full(clinical+echo2)":["age","male","cancer"]+E2}
NB=1000; PEN=0.05

def log(*a):
    m=" ".join(str(x) for x in a); print(m,flush=True)
    open("C:/Users/jeane/projects/echo_traj_hf/abstract/a1_p1.log","a",encoding="utf-8").write(m+"\n")

def fit_cox(tr, cols, pen=PEN):
    imp=SimpleImputer(strategy="median",keep_empty_features=True).fit(tr[cols])
    A=imp.transform(tr[cols]); keep=np.nanstd(A,axis=0)>1e-8; A=A[:,keep]
    sc=StandardScaler().fit(A); names=[f"f{i}" for i in range(int(keep.sum()))]
    d=pd.DataFrame(sc.transform(A),columns=names); d["T"]=tr["time"].values; d["E"]=tr["event"].values
    cph=CoxPHFitter(penalizer=pen).fit(d,"T","E")
    return cph,imp,sc,keep,names

def risk(cph,imp,sc,keep,names,df,cols):
    A=sc.transform(imp.transform(df[cols])[:,keep])
    return cph.predict_partial_hazard(pd.DataFrame(A,columns=names)).values.ravel()

def main():
    C=pd.read_csv("C:/Users/jeane/projects/echo_traj_hf/data/cohort.csv")
    for c in FS["echo_full(clinical+echo2)"]:
        C[c]=pd.to_numeric(C[c],errors="coerce")
    log("="*78)
    log("PROJECT 1  echo -> 1-yr incident HF")
    log(f"FULL cohort: n={len(C)} patients | incident-HF events={int(C.event.sum())} "
        f"({C.event.mean()*100:.2f}%) | cancer pts={int(C.cancer.sum())} (events {int(C[C.cancer==1].event.sum())})")

    # ---------------- ITEM 2: the split, stated precisely ----------------
    rng=np.random.default_rng(7); subs=C.subject_id.unique(); rng.shuffle(subs)
    test_ids=set(subs[:int(0.3*len(subs))])
    tr=C[~C.subject_id.isin(test_ids)].copy(); te=C[C.subject_id.isin(test_ids)].copy()
    log("\n[ITEM 2] COHORT SPLIT (patient-level 70/30, seed 7; 1 row/patient):")
    log(f"  TRAIN n={len(tr)} patients | events={int(tr.event.sum())} ({tr.event.mean()*100:.2f}%)")
    log(f"  TEST  n={len(te)} patients | events={int(te.event.sum())} ({te.event.mean()*100:.2f}%)")
    log(f"  => held-out test is {len(te)} patients, NOT ~100. (Held-out fraction = 30% of unique patients.)")

    # ---------------- fit each model on TRAIN, risk on TEST ----------------
    Tte=te["time"].values; Ete=te["event"].values.astype(int)
    risks={}
    for name,cols in FS.items():
        cph,imp,sc,keep,names=fit_cox(tr,cols)
        risks[name]=risk(cph,imp,sc,keep,names,te,cols)

    # ---------------- ITEM 1 + ITEM 6: held-out C-index + bootstrap CI ----------------
    def cidx_idx(r,idx): return concordance_index(Tte[idx],-r[idx],Ete[idx])
    point={name:concordance_index(Tte,-risks[name],Ete) for name in FS}
    rng2=np.random.default_rng(0); n=len(te)
    bootC={name:[] for name in FS}; bootD={"echo_minus_lvef":[],"echo_minus_clinical":[]}
    for _ in range(NB):
        idx=rng2.integers(0,n,n)
        if Ete[idx].sum()<2: continue
        cs={name:cidx_idx(risks[name],idx) for name in FS}
        for name in FS: bootC[name].append(cs[name])
        bootD["echo_minus_lvef"].append(cs["echo_full(clinical+echo2)"]-cs["lvef_only"])
        bootD["echo_minus_clinical"].append(cs["echo_full(clinical+echo2)"]-cs["clinical_age_sex_cancer"])
    def ci(b): b=np.array(b); return np.percentile(b,2.5),np.percentile(b,97.5)
    log("\n[ITEM 1 & 6] HELD-OUT TEST C-index (model locked on train) + 95% bootstrap CI "
        f"(x{NB}, resampling {len(te)} test patients, {int(Ete.sum())} events):")
    for name in FS:
        lo,hi=ci(bootC[name])
        log(f"  {name:28s} C={point[name]:.4f}  95% CI [{lo:.4f}, {hi:.4f}]   (test n={len(te)}, events={int(Ete.sum())})")
    log("\n  KEY COMPARISONS (paired bootstrap on same resampled patients):")
    for k,lab in [("echo_minus_lvef","echo_full  -  LVEF-alone"),
                  ("echo_minus_clinical","echo_full  -  clinical(age/sex/cancer)")]:
        b=np.array(bootD[k]); lo,hi=ci(b)
        pt=point["echo_full(clinical+echo2)"]-(point["lvef_only"] if "lvef" in k else point["clinical_age_sex_cancer"])
        frac_gt0=(b>0).mean()
        log(f"  d({lab}) = {pt:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  (P(d>0)={frac_gt0:.3f})")

    # ---------------- repeated-5-fold CV C-index (the currently quoted 0.71) ----------------
    log("\n[CONTEXT] repeated 5-fold CV C-index on FULL cohort (the currently-quoted method), "
        "per-repeat mean +/- SD (10 repeats):")
    y=C["event"].astype(int).values; T=C["time"].values
    for name,cols in FS.items():
        X=C[cols].apply(pd.to_numeric,errors="coerce")
        rskf=RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=42); per={}
        for si,(a,b) in enumerate(rskf.split(X,y)):
            rep=si//5
            imp=SimpleImputer(strategy="median",keep_empty_features=True).fit(X.iloc[a])
            Aa=imp.transform(X.iloc[a]); keep=np.nanstd(Aa,axis=0)>1e-8; Aa=Aa[:,keep]
            sc=StandardScaler().fit(Aa); nm=[f"f{i}" for i in range(int(keep.sum()))]
            dtr=pd.DataFrame(sc.transform(Aa),columns=nm); dtr["T"]=T[a]; dtr["E"]=y[a]
            try:
                cph=CoxPHFitter(penalizer=PEN).fit(dtr,"T","E")
                rk=cph.predict_partial_hazard(pd.DataFrame(sc.transform(imp.transform(X.iloc[b])[:,keep]),columns=nm)).values.ravel()
                per.setdefault(rep,[]).append(concordance_index(T[b],-rk,y[b]))
            except Exception: per.setdefault(rep,[]).append(np.nan)
        v=np.array([np.nanmean(x) for x in per.values()])
        log(f"  {name:28s} CV C={np.nanmean(v):.4f} +/- {np.nanstd(v):.4f}  (n={len(C)}, events={int(y.sum())})")
    log("\nDONE a1_p1.")

if __name__=="__main__": main()
