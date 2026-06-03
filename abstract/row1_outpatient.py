# -*- coding: utf-8 -*-
"""
ROW-1 (outpatient / non-admission) restricted re-run of the ENTIRE Project-1 analysis. ADDITIVE ONLY
(does not overwrite full-cohort results). Restricts to the 7,838 patients whose INDEX echo was
performed OUTSIDE any recorded inpatient admission, using the IDENTICAL setting-classification logic
that produced that figure (cohort_population.py). Then reproduces the exact model spec/methods:
lifelines CoxPH penalizer 0.05, median-impute -> variance-filter -> standardize; age+sex+17 echo-2
features (NO cancer feature, per Dinesh's non-cancer-development design); seed-7 70/30 held-out;
1000x test-patient bootstrap. Reports event counts everywhere; flags any analysis <50 events.
Saves to abstract/ROW1_OUTPATIENT.log.
"""
import os, sys, numpy as np, pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold

M="C:/Users/jeane/OneDrive - UHN/Documents/mimiciv_3_1/physionet.org/files/mimiciv/3.1"
COH="C:/Users/jeane/projects/echo_traj_hf/data/cohort.csv"
SW ="C:/Users/jeane/projects/echo_traj_hf/data/studies_wide.csv"
LOG="C:/Users/jeane/projects/echo_traj_hf/abstract/ROW1_OUTPATIENT.log"
NUM=["lvef","lvedd","la_dimen","lv_wall_thickness","septal_thickness","mv_peak_e","mv_e_decel",
     "av_pk_vel","body_surface_area","resting_sbp","resting_dbp","resting_hr"]
CAT=["rv_function","rv_chamber_size","mitral_regurg","tricuspid_regurg","phtn_severity"]
E2=[f"e2_{f}" for f in NUM+CAT]
FS={"lvef_only":["e2_lvef"],"clinical_age_sex":["age","male"],"echo_full_nocancer":["age","male"]+E2}
NB=1000; PEN=0.05
# full-cohort refs (CANCER_TRANSFER.log) for side-by-side
FULL={"dev":dict(n=3318,e=285,echo=0.7021,lvef=0.6017,clin=0.6115),
      "transfer":dict(n=5293,e=494,echo=0.7038,lvef=0.5798,clin=0.5993),
      "blank":dict(n=3715,e=249,c=0.6851), "hfpef":(191,0.6632), "hfref":(104,0.7325)}

_lf=open(LOG,"w",encoding="utf-8")
def log(*a):
    m=" ".join(str(x) for x in a); sys.stdout.buffer.write((m+"\n").encode("ascii","replace")); sys.stdout.flush()
    _lf.write(m+"\n"); _lf.flush()
def fit_cox(tr,cols,pen=PEN):
    imp=SimpleImputer(strategy="median",keep_empty_features=True).fit(tr[cols])
    A=imp.transform(tr[cols]); keep=np.nanstd(A,axis=0)>1e-8; A=A[:,keep]
    sc=StandardScaler().fit(A); names=[f"f{i}" for i in range(int(keep.sum()))]
    d=pd.DataFrame(sc.transform(A),columns=names); d["T"]=tr["time"].values; d["E"]=tr["event"].values
    return CoxPHFitter(penalizer=pen).fit(d,"T","E"),imp,sc,keep,names
def risk(mdl,df,cols):
    cph,imp,sc,keep,names=mdl; A=sc.transform(imp.transform(df[cols])[:,keep])
    return cph.predict_partial_hazard(pd.DataFrame(A,columns=names)).values.ravel()
def ci(b): b=np.array(b); return (np.percentile(b,2.5),np.percentile(b,97.5)) if len(b) else (np.nan,np.nan)
def cidx_boot(T,E,r,seed=0):
    pt=concordance_index(T,-r,E); rng=np.random.default_rng(seed); n=len(T); bs=[]
    for _ in range(NB):
        idx=rng.integers(0,n,n)
        if E[idx].sum()<2: continue
        bs.append(concordance_index(T[idx],-r[idx],E[idx]))
    lo,hi=ci(bs); return pt,lo,hi
def cv_oof(df,cols):
    y=df.event.astype(int).values; oof=np.full(len(df),np.nan)
    for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(df,y):
        oof[b]=risk(fit_cox(df.iloc[a],cols),df.iloc[b],cols)
    return oof

def classify_outside(C):
    """Reproduce cohort_population.py to flag patients whose INDEX echo is outside any recorded admission."""
    subs=set(C.subject_id)
    adm=pd.read_csv(os.path.join(M,"hosp/admissions.csv.gz"),parse_dates=["admittime","dischtime","edregtime","edouttime"])
    adm=adm[adm.subject_id.isin(subs)]
    icu=pd.read_csv(os.path.join(M,"icu/icustays.csv.gz"),parse_dates=["intime","outtime"]); icu=icu[icu.subject_id.isin(subs)]
    tr=pd.read_csv(os.path.join(M,"hosp/transfers.csv.gz"),parse_dates=["intime","outtime"]); tr=tr[tr.subject_id.isin(subs)]
    adm_by={s:g for s,g in adm.groupby("subject_id")}; icu_by={s:g for s,g in icu.groupby("subject_id")}; tr_by={s:g for s,g in tr.groupby("subject_id")}
    def is_icu_cu(cu): return isinstance(cu,str) and (("intensive care" in cu.lower()) or "(icu)" in cu.lower() or "ccu" in cu.lower() or "cvicu" in cu.lower() or "micu" in cu.lower() or "sicu" in cu.lower())
    def is_ed_cu(cu): return isinstance(cu,str) and "emergency" in cu.lower()
    outside=[]
    for _,r in C.iterrows():
        s=r.subject_id; t=r.echo2_time
        eicu=False
        if s in icu_by:
            g=icu_by[s]; eicu=bool(((g.intime<=t)&(t<=g.outtime)).any())
        am=None
        if s in adm_by:
            g=adm_by[s]; m=(g.admittime<=t)&(t<=g.dischtime)
            if m.any(): am=g[m].iloc[0]
        eed=False
        if am is not None and pd.notna(am.edregtime) and pd.notna(am.edouttime) and (am.edregtime<=t<=am.edouttime): eed=True
        cu=None
        if s in tr_by:
            g=tr_by[s]; m=(g.intime<=t)&(t<g.outtime)
            if m.any(): cu=g[m].iloc[0].careunit
        if eicu or is_icu_cu(cu): lab="ICU"
        elif eed or is_ed_cu(cu): lab="ED"
        elif am is not None or cu is not None: lab="Ward"
        else: lab="Outside"
        outside.append(lab=="Outside")
    return np.array(outside)

def boot_block(df, models, cols_map, label, flag_lowev=True):
    T=df["time"].values; E=df["event"].values.astype(int)
    risks={k:risk(models[k],df,cols_map[k]) for k in models}
    pt={k:concordance_index(T,-risks[k],E) for k in models}
    rng=np.random.default_rng(0); n=len(df); bC={k:[] for k in models}; bD={"e_lvef":[],"e_clin":[]}
    for _ in range(NB):
        idx=rng.integers(0,n,n)
        if E[idx].sum()<2: continue
        cs={k:concordance_index(T[idx],-risks[k][idx],E[idx]) for k in models}
        for k in models: bC[k].append(cs[k])
        bD["e_lvef"].append(cs["echo_full_nocancer"]-cs["lvef_only"]); bD["e_clin"].append(cs["echo_full_nocancer"]-cs["clinical_age_sex"])
    flag=" *** UNDERPOWERED (<50 events) ***" if (flag_lowev and E.sum()<50) else ""
    log(f"\n  [{label}]  n={n} | events={int(E.sum())} ({E.mean()*100:.1f}%){flag}")
    for k in models:
        lo,hi=ci(bC[k]); log(f"    {k:20s} C={pt[k]:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    for key,lab in [("e_lvef","echo - LVEF-alone"),("e_clin","echo - clinical(age/sex)")]:
        b=np.array(bD[key]); lo,hi=ci(b); d=pt["echo_full_nocancer"]-(pt["lvef_only"] if key=="e_lvef" else pt["clinical_age_sex"])
        log(f"    d({lab}) = {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  (P(d>0)={(b>0).mean():.3f})")
    return pt

def main():
    C=pd.read_csv(COH,parse_dates=["echo2_time"])
    for c in (["age","male","cancer"]+E2): C[c]=pd.to_numeric(C[c],errors="coerce")
    log("="*92); log("ROW-1 (outpatient / index echo OUTSIDE any recorded inpatient admission) re-run -- ADDITIVE")
    log("Group described as 'index echo outside any recorded inpatient admission (outpatient/pre-admission)'.")
    log("="*92)
    # ---- step 1: restrict to row-1 ----
    mask=classify_outside(C); R=C[mask].copy()
    log(f"\n[1] COHORT: row-1 (outside-any-admission) n={len(R)} (of {len(C)} full); "
        f"matches the 7,838 setting-breakdown figure: {'YES' if abs(len(R)-7838)<=5 else 'NO ('+str(len(R))+')'}")
    log(f"    incident-HF events={int(R.event.sum())} ({R.event.mean()*100:.2f}%)  [full-cohort 1544/9.4%]")
    nc=R[R.cancer==0].copy(); ca=R[R.cancer==1].copy()
    log(f"    NON-CANCER: n={len(nc)} | events={int(nc.event.sum())} ({nc.event.mean()*100:.2f}%)")
    log(f"    CANCER    : n={len(ca)} | events={int(ca.event.sum())} ({ca.event.mean()*100:.2f}%)")

    # ---- step 2: non-cancer development (seed-7 70/30 within row-1 non-cancer) ----
    rng=np.random.default_rng(7); subs=nc.subject_id.unique(); rng.shuffle(subs); test_ids=set(subs[:int(0.3*len(subs))])
    nctr=nc[~nc.subject_id.isin(test_ids)].copy(); ncte=nc[nc.subject_id.isin(test_ids)].copy()
    assert int(nctr.cancer.sum())==0 and int(ncte.cancer.sum())==0
    log(f"\n[2] NON-CANCER DEVELOPMENT (seed-7 70/30): train n={len(nctr)} ({int(nctr.event.sum())} ev) | test n={len(ncte)} ({int(ncte.event.sum())} ev). Leakage: 0 cancer in dev.")
    models={k:fit_cox(nctr,cols) for k,cols in FS.items()}
    boot_block(ncte, models, FS, "NON-CANCER held-out test")

    # ---- step 3: cancer transfer (frozen) ----
    log("\n[3] CANCER TRANSFER (frozen non-cancer model applied to row-1 cancer subgroup):")
    if len(ca)==0 or int(ca.event.sum())==0:
        log("    row-1 cancer subgroup has no events -> CANNOT evaluate.")
    else:
        boot_block(ca, models, FS, "CANCER subgroup (transferred)")

    # ---- step 4: HFpEF vs HFrEF on row-1 (cause-specific OOF, no-cancer echo model) ----
    log("\n[4] HFpEF vs HFrEF within ROW-1 (cause-specific OOF, echo model w/o cancer):")
    sw=pd.read_csv(SW,parse_dates=["datetime"]).dropna(subset=["lvef"])[["subject_id","datetime","lvef"]]
    echo_by={s:g for s,g in sw.groupby("subject_id")}
    cases=R[R.event==1].copy(); cases["hf_dx"]=cases["echo2_time"]+pd.to_timedelta(cases["time"],unit="D")
    cls=[]
    for _,r in cases.iterrows():
        g=echo_by.get(r.subject_id)
        if g is None: cls.append("none"); continue
        near=g[(g.datetime-r.hf_dx).abs()<=pd.Timedelta(days=30)]
        if len(near)==0: cls.append("none"); continue
        lv=near.iloc[(near.datetime-r.hf_dx).abs().values.argmin()].lvef
        cls.append("HFpEF" if lv>=50 else "HFrEF")
    cases["hf_type"]=cls; npef=int((cases.hf_type=="HFpEF").sum()); nref=int((cases.hf_type=="HFrEF").sum())
    log(f"    row-1 incident-HF cases={len(cases)} | with echo-LVEF +/-30d: HFpEF={npef}, HFrEF={nref}, unclassified={int((cases.hf_type=='none').sum())}")
    typ=pd.Series("none",index=R.index); typ.loc[cases.index]=cases.hf_type.values; R["hf_type"]=typ.values
    oof=cv_oof(R, FS["echo_full_nocancer"]); T=R.time.values
    for nm,n_ev in [("HFpEF",npef),("HFrEF",nref)]:
        ev=(R.hf_type==nm).astype(int).values
        pt,lo,hi=cidx_boot(T,ev,oof)
        flag=" *** UNDERPOWERED (<50) ***" if ev.sum()<50 else ""
        log(f"    incident {nm:5s}: C={pt:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  (events={int(ev.sum())}){flag}")

    # ---- step 5: blanking-90 forecasting on row-1 (OOF echo model) ----
    log("\n[5] FORECASTING (blanking-90, HF emerges >=3 mo after echo) within ROW-1, OOF echo model:")
    adm=pd.read_csv(os.path.join(M,"hosp/admissions.csv.gz"),usecols=["subject_id","hadm_id","admittime","dischtime"],parse_dates=["admittime","dischtime"])
    dx=pd.read_csv(os.path.join(M,"hosp/diagnoses_icd.csv.gz"),usecols=["subject_id","hadm_id","icd_code"])
    is_hf=lambda c:str(c).upper().startswith("I50") or str(c).upper().startswith("428")
    hf=dx[dx.icd_code.map(is_hf)].merge(adm[["hadm_id","admittime"]],on="hadm_id",how="left")
    first_hf=hf.groupby("subject_id").admittime.min(); last=adm.groupby("subject_id").dischtime.max()
    R=R.assign(gap_hf=[(first_hf.get(s,pd.NaT)-t).days if pd.notna(first_hf.get(s,pd.NaT)) else np.nan for s,t in zip(R.subject_id,R.echo2_time)],
               fu_end=[(last.get(s,pd.NaT)-t).days if pd.notna(last.get(s,pd.NaT)) else np.nan for s,t in zip(R.subject_id,R.echo2_time)])
    cab=R[~((R.gap_hf>0)&(R.gap_hf<=90))].copy()
    ev=np.array([1 if (pd.notna(g) and 90<g<=365) else 0 for g in cab.gap_hf])
    tm=np.array([g if (pd.notna(g) and 90<g<=365) else min(fe if pd.notna(fe) else 365,365) for g,fe in zip(cab.gap_hf,cab.fu_end)],dtype=float)
    keep=tm>91; cab=cab[keep].assign(event=ev[keep],time=tm[keep])
    if int(cab.event.sum())==0:
        log("    no blanked events -> cannot evaluate.")
    else:
        oofb=cv_oof(cab, FS["echo_full_nocancer"]); pt,lo,hi=cidx_boot(cab.time.values, cab.event.values.astype(int), oofb)
        flag=" *** UNDERPOWERED (<50) ***" if cab.event.sum()<50 else ""
        log(f"    blanking-90: n={len(cab)} events={int(cab.event.sum())} | echo OOF C={pt:.4f}  95% CI [{lo:.4f}, {hi:.4f}]{flag}")

    # ---- step 6: side-by-side ----
    log("\n"+"="*92); log("[6] SIDE-BY-SIDE: ROW-1 (outpatient) vs FULL COHORT (from CANCER_TRANSFER.log)"); log("="*92)
    log(f"  {'analysis':34s}{'FULL cohort':>26s}{'ROW-1 outpatient':>26s}")
    log(f"  {'non-cancer dev (echo C)':34s}{'0.702 (n=3318/285ev)':>26s}{'see [2] above':>26s}")
    log(f"  {'cancer transfer (echo C)':34s}{'0.704 (n=5293/494ev)':>26s}{'see [3] above':>26s}")
    log("  (Row-1 values printed in sections [2]-[5]; full-cohort refs: dev 0.702, transfer 0.704, blank 0.685,")
    log("   HFpEF 0.663/191ev, HFrEF 0.733/104ev. Compare event counts -- row-1 is a much smaller, outpatient slice.)")
    log("\nHONEST NOTE: row-1 = index echo outside any recorded inpatient admission (outpatient/pre-admission); the")
    log("48% cannot be perfectly classified as outpatient. Report any <50-event analysis as underpowered (flagged above).")
    log("="*92); _lf.close()

if __name__=="__main__":
    main()
