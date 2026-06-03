# -*- coding: utf-8 -*-
"""
CANCER-TRANSFER reanalysis (Dinesh's requested design). ADDITIVE ONLY -- does not modify or
overwrite any existing full-cohort result/file.

DEVELOP the incident-HF Cox model in NON-CANCER patients only (cancer REMOVED as a feature),
then APPLY the frozen model UNCHANGED to the ENTIRE cancer subgroup (external application; cancer
patients never seen in training). Reproduces the existing model spec exactly (lifelines CoxPH,
penalizer 0.05, median-impute -> variance-filter -> standardize; same echo-2 + age + sex features;
seed-7 70/30 split; 1000x test-patient bootstrap), per abstract/a1_p1_heldout_boot.py.

Saves to abstract/CANCER_TRANSFER.log.
"""
import os, sys, numpy as np, pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

HOSP="C:/Users/jeane/OneDrive - UHN/Documents/mimiciv_3_1/physionet.org/files/mimiciv/3.1/hosp"
COH="C:/Users/jeane/projects/echo_traj_hf/data/cohort.csv"
SW ="C:/Users/jeane/projects/echo_traj_hf/data/studies_wide.csv"
LOG="C:/Users/jeane/projects/echo_traj_hf/abstract/CANCER_TRANSFER.log"
NUM=["lvef","lvedd","la_dimen","lv_wall_thickness","septal_thickness","mv_peak_e","mv_e_decel",
     "av_pk_vel","body_surface_area","resting_sbp","resting_dbp","resting_hr"]
CAT=["rv_function","rv_chamber_size","mitral_regurg","tricuspid_regurg","phtn_severity"]
E2=[f"e2_{f}" for f in NUM+CAT]
# NOTE: 'cancer' REMOVED from every feature set (model developed in non-cancer patients).
FS={"lvef_only":["e2_lvef"], "clinical_age_sex":["age","male"], "echo_full_nocancer":["age","male"]+E2}
NB=1000; PEN=0.05
# original FULL-cohort held-out refs (a1_p1.log) for context
REF_FULL={"lvef_only":0.5953,"clinical_age_sex":0.6276,"echo_full_nocancer":0.7313}

_lf=open(LOG,"w",encoding="utf-8")
def log(*a):
    m=" ".join(str(x) for x in a); sys.stdout.buffer.write((m+"\n").encode("ascii","replace")); sys.stdout.flush()
    _lf.write(m+"\n"); _lf.flush()
def fit_cox(tr, cols, pen=PEN):
    imp=SimpleImputer(strategy="median",keep_empty_features=True).fit(tr[cols])
    A=imp.transform(tr[cols]); keep=np.nanstd(A,axis=0)>1e-8; A=A[:,keep]
    sc=StandardScaler().fit(A); names=[f"f{i}" for i in range(int(keep.sum()))]
    d=pd.DataFrame(sc.transform(A),columns=names); d["T"]=tr["time"].values; d["E"]=tr["event"].values
    return CoxPHFitter(penalizer=pen).fit(d,"T","E"),imp,sc,keep,names
def risk(mdl,df,cols):
    cph,imp,sc,keep,names=mdl; A=sc.transform(imp.transform(df[cols])[:,keep])
    return cph.predict_partial_hazard(pd.DataFrame(A,columns=names)).values.ravel()
def ci(b): b=np.array(b); return np.percentile(b,2.5),np.percentile(b,97.5)
def boot_block(T,E,risks,label,extra_delta=True):
    """1000x patient bootstrap C-index + CI for each model, + echo-LVEF/echo-clinical deltas."""
    pt={k:concordance_index(T,-risks[k],E) for k in risks}
    rng=np.random.default_rng(0); n=len(T); bC={k:[] for k in risks}; bD={"e_lvef":[],"e_clin":[]}
    for _ in range(NB):
        idx=rng.integers(0,n,n)
        if E[idx].sum()<2: continue
        cs={k:concordance_index(T[idx],-risks[k][idx],E[idx]) for k in risks}
        for k in risks: bC[k].append(cs[k])
        if extra_delta:
            bD["e_lvef"].append(cs["echo_full_nocancer"]-cs["lvef_only"])
            bD["e_clin"].append(cs["echo_full_nocancer"]-cs["clinical_age_sex"])
    log(f"\n  [{label}]  n={n} | events={int(E.sum())} ({E.mean()*100:.1f}%)")
    for k in risks:
        lo,hi=ci(bC[k]); ref=REF_FULL.get(k)
        log(f"    {k:20s} C={pt[k]:.4f}  95% CI [{lo:.4f}, {hi:.4f}]"+(f"   (full-cohort ref {ref:.4f})" if ref else ""))
    if extra_delta:
        for key,lab in [("e_lvef","echo_full - LVEF-alone"),("e_clin","echo_full - clinical(age/sex)")]:
            b=np.array(bD[key]); lo,hi=ci(b)
            d=pt["echo_full_nocancer"]-(pt["lvef_only"] if key=="e_lvef" else pt["clinical_age_sex"])
            log(f"    d({lab}) = {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  (P(d>0)={(b>0).mean():.3f})")
    return pt

def main():
    C=pd.read_csv(COH,parse_dates=["echo2_time"])
    for c in (["age","male","cancer"]+E2): C[c]=pd.to_numeric(C[c],errors="coerce")
    log("="*90); log("CANCER-TRANSFER: develop in NON-CANCER, apply (frozen) to CANCER. 'cancer' removed as a feature.")
    log("Model = lifelines CoxPH penalizer 0.05; features = age, sex, 17 echo-2 measures (NO cancer).")
    log("="*90)
    # ---------- step 1: split ----------
    nc=C[C.cancer==0].copy(); ca=C[C.cancer==1].copy()
    log(f"\n[1] GROUPS (cancer flag = ICD C00-C97/140-208/Z51.11, as in build_cohort.py):")
    log(f"    NON-CANCER: n={len(nc)} | HF events={int(nc.event.sum())} ({nc.event.mean()*100:.2f}%)")
    log(f"    CANCER    : n={len(ca)} | HF events={int(ca.event.sum())} ({ca.event.mean()*100:.2f}%)")
    log(f"    (full cohort {len(C)} / {int(C.event.sum())} events; cancer is {len(ca)/len(C)*100:.1f}% of cohort)")

    # ---------- step 3: develop in non-cancer, seed-7 70/30 within non-cancer ----------
    rng=np.random.default_rng(7); subs=nc.subject_id.unique(); rng.shuffle(subs)
    test_ids=set(subs[:int(0.3*len(subs))])
    nctr=nc[~nc.subject_id.isin(test_ids)].copy(); ncte=nc[nc.subject_id.isin(test_ids)].copy()
    # ---------- step 6: leakage check ----------
    assert int(nctr.cancer.sum())==0 and int(ncte.cancer.sum())==0, "LEAKAGE: cancer patient in non-cancer dev set"
    log(f"\n[6] LEAKAGE CHECK: cancer patients in non-cancer TRAIN={int(nctr.cancer.sum())}, in non-cancer TEST={int(ncte.cancer.sum())}  -> CLEAN")
    log(f"\n[3] DEVELOPMENT in NON-CANCER (seed-7 70/30): train n={len(nctr)} ({int(nctr.event.sum())} ev) | test n={len(ncte)} ({int(ncte.event.sum())} ev)")
    models={k:fit_cox(nctr,cols) for k,cols in FS.items()}        # locked on non-cancer train
    rnc={k:risk(models[k],ncte,FS[k]) for k in FS}
    boot_block(ncte["time"].values, ncte["event"].values.astype(int), rnc, "NON-CANCER held-out test")

    # ---------- step 4: transfer frozen model to ENTIRE cancer subgroup ----------
    log("\n[4] TRANSFER: models FROZEN (fit on non-cancer train) applied UNCHANGED to the ENTIRE cancer subgroup:")
    rca={k:risk(models[k],ca,FS[k]) for k in FS}
    boot_block(ca["time"].values, ca["event"].values.astype(int), rca, "CANCER subgroup (transferred)")

    # ---------- step 5a: blanking-90 forecasting in cancer (transferred echo model) ----------
    log("\n[5a] FORECASTING in cancer (transferred echo model), blanking-90 (HF emerges >=3 mo after echo):")
    adm=pd.read_csv(os.path.join(HOSP,"admissions.csv.gz"),usecols=["subject_id","hadm_id","admittime","dischtime"])
    adm["admittime"]=pd.to_datetime(adm.admittime); adm["dischtime"]=pd.to_datetime(adm.dischtime)
    dx=pd.read_csv(os.path.join(HOSP,"diagnoses_icd.csv.gz"),usecols=["subject_id","hadm_id","icd_code"])
    is_hf=lambda c:str(c).upper().startswith("I50") or str(c).upper().startswith("428")
    hf=dx[dx.icd_code.map(is_hf)].merge(adm[["hadm_id","admittime"]],on="hadm_id",how="left")
    first_hf=hf.groupby("subject_id").admittime.min(); last=adm.groupby("subject_id").dischtime.max()
    pat=pd.read_csv(os.path.join(HOSP,"patients.csv.gz"),usecols=["subject_id","dod"]); pat["dod"]=pd.to_datetime(pat.dod,errors="coerce"); dod=pat.set_index("subject_id").dod
    ca=ca.assign(
        gap_hf=[(first_hf.get(s,pd.NaT)-t).days if pd.notna(first_hf.get(s,pd.NaT)) else np.nan for s,t in zip(ca.subject_id,ca.echo2_time)],
        fu_end=[(max([x for x in [last.get(s,pd.NaT),dod.get(s,pd.NaT)] if pd.notna(x)],default=pd.NaT)-t).days for s,t in zip(ca.subject_id,ca.echo2_time)])
    re_ca=risk(models["echo_full_nocancer"],ca,FS["echo_full_nocancer"])   # frozen transferred risk
    mask=~((ca.gap_hf>0)&(ca.gap_hf<=90))
    cab=ca[mask].copy(); rb=re_ca[mask.values]
    ev=np.array([1 if (pd.notna(g) and 90<g<=365) else 0 for g in cab.gap_hf])
    tm=np.array([g if (pd.notna(g) and 90<g<=365) else min(fe if pd.notna(fe) else 365,365) for g,fe in zip(cab.gap_hf,cab.fu_end)],dtype=float)
    keep=tm>91; cab=cab[keep]; rb=rb[keep]; ev=ev[keep]; tm=tm[keep]
    pt=concordance_index(tm,-rb,ev); rng=np.random.default_rng(0); n=len(tm); bs=[]
    for _ in range(NB):
        idx=rng.integers(0,n,n)
        if ev[idx].sum()<2: continue
        bs.append(concordance_index(tm[idx],-rb[idx],ev[idx]))
    lo,hi=ci(bs)
    log(f"    cancer blanking-90: n={len(cab)} events={int(ev.sum())} | transferred echo C={pt:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

    # ---------- step 5b: HFpEF vs HFrEF in cancer (transferred echo model) ----------
    log("\n[5b] HFpEF vs HFrEF among CANCER incident-HF cases (transferred echo model, cause-specific):")
    sw=pd.read_csv(SW,parse_dates=["datetime"]).dropna(subset=["lvef"])[["subject_id","datetime","lvef"]]
    echo_by={s:g for s,g in sw.groupby("subject_id")}
    cases=ca[ca.event==1].copy(); cases["hf_dx"]=cases["echo2_time"]+pd.to_timedelta(cases["time"],unit="D")
    cls=[]
    for _,r in cases.iterrows():
        g=echo_by.get(r.subject_id)
        if g is None: cls.append("none"); continue
        near=g[(g.datetime-r.hf_dx).abs()<=pd.Timedelta(days=30)]
        if len(near)==0: cls.append("none"); continue
        lv=near.iloc[(near.datetime-r.hf_dx).abs().values.argmin()].lvef
        cls.append("HFpEF" if lv>=50 else "HFrEF")
    cases["hf_type"]=cls
    npef=int((cases.hf_type=="HFpEF").sum()); nref=int((cases.hf_type=="HFrEF").sum())
    log(f"    cancer cases={len(cases)} | with echo-LVEF +/-30d of dx: HFpEF={npef}, HFrEF={nref}, unclassified={int((cases.hf_type=='none').sum())}")
    typ=pd.Series("none",index=ca.index); typ.loc[cases.index]=cases.hf_type.values; ca["hf_type"]=typ.values
    T=ca.time.values
    def cause_c(evname):
        ev=(ca.hf_type==evname).astype(int).values
        if ev.sum()<15:
            log(f"    incident {evname}: events={int(ev.sum())} -> TOO FEW for a stable cause-specific C-index (reported with caution)")
        pt=concordance_index(T,-re_ca,ev); rng=np.random.default_rng(0); n=len(ca); bs=[]
        for _ in range(NB):
            idx=rng.integers(0,n,n)
            if ev[idx].sum()<2: continue
            bs.append(concordance_index(T[idx],-re_ca[idx],ev[idx]))
        lo,hi=ci(bs); log(f"    incident {evname:5s} (transferred): C={pt:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  (events={int(ev.sum())})")
    cause_c("HFpEF"); cause_c("HFrEF")

    log("\n"+"="*90)
    log("SUMMARY: model developed in NON-CANCER only (cancer never in training; cancer feature removed),")
    log("then applied frozen to the cancer subgroup = external-application (transfer) performance. All numbers above.")
    log("="*90); _lf.close()

if __name__=="__main__":
    main()
