# -*- coding: utf-8 -*-
"""
AHA abstract, Project 1, ITEM 3: HFpEF vs HFrEF.
For each INCIDENT-HF case, find an echo LVEF within +/-30 days of the HF diagnosis date and
classify the event: HFpEF (LVEF>=50) vs HFrEF (LVEF<50). Then report how well the baseline
echo model (clinical+echo-2) discriminates incident HFpEF and incident HFrEF SEPARATELY
(cause-specific C-index: the other HF type and unclassified HF cases are censored at their event
time). Prints all counts. HF dx date reconstructed as echo2_time + time (exactly how `time` was
built for event==1 in build_cohort).
"""
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold

NUM=["lvef","lvedd","la_dimen","lv_wall_thickness","septal_thickness","mv_peak_e","mv_e_decel",
     "av_pk_vel","body_surface_area","resting_sbp","resting_dbp","resting_hr"]
CAT=["rv_function","rv_chamber_size","mitral_regurg","tricuspid_regurg","phtn_severity"]
COLS=["age","male","cancer"]+[f"e2_{f}" for f in NUM+CAT]
WIN=30; PEN=0.05
def log(*a):
    m=" ".join(str(x) for x in a); print(m,flush=True)
    open("C:/Users/jeane/projects/echo_traj_hf/abstract/a3_hfpef.log","a",encoding="utf-8").write(m+"\n")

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
    for c in COLS: C[c]=pd.to_numeric(C[c],errors="coerce")
    sw=pd.read_csv("C:/Users/jeane/projects/echo_traj_hf/data/studies_wide.csv",parse_dates=["datetime"])
    sw=sw.dropna(subset=["lvef"])[["subject_id","datetime","lvef"]]
    echo_by={s:g for s,g in sw.groupby("subject_id")}

    cases=C[C.event==1].copy()
    cases["hf_dx_time"]=cases["echo2_time"]+pd.to_timedelta(cases["time"],unit="D")
    log("="*78); log("PROJECT 1  ITEM 3: HFpEF vs HFrEF among incident-HF cases")
    log(f"  incident-HF cases total = {len(cases)}")
    lvef_at_dx=[]; cls=[]
    for _,r in cases.iterrows():
        g=echo_by.get(r.subject_id)
        if g is None: lvef_at_dx.append(np.nan); cls.append("no_echo"); continue
        dt=(g.datetime-r.hf_dx_time).abs()
        near=g[dt<=pd.Timedelta(days=WIN)]
        if len(near)==0: lvef_at_dx.append(np.nan); cls.append("no_echo_in_window"); continue
        lv=near.iloc[(near.datetime-r.hf_dx_time).abs().values.argmin()].lvef
        lvef_at_dx.append(lv); cls.append("HFpEF" if lv>=50 else "HFrEF")
    cases["lvef_at_dx"]=lvef_at_dx; cases["hf_type"]=cls
    nwith=int(cases.hf_type.isin(["HFpEF","HFrEF"]).sum())
    npef=int((cases.hf_type=="HFpEF").sum()); nref=int((cases.hf_type=="HFrEF").sum())
    log(f"  cases with an echo-LVEF within +/-{WIN}d of HF dx = {nwith} / {len(cases)} "
        f"({nwith/len(cases)*100:.1f}%)")
    log(f"    -> HFpEF (LVEF>=50) = {npef}   |   HFrEF (LVEF<50) = {nref}")
    log(f"    (no echo in window / no echo = {int((cases.hf_type=='no_echo_in_window').sum())} / "
        f"{int((cases.hf_type=='no_echo').sum())})")
    log(f"  median LVEF at dx: HFpEF {cases[cases.hf_type=='HFpEF'].lvef_at_dx.median():.0f} | "
        f"HFrEF {cases[cases.hf_type=='HFrEF'].lvef_at_dx.median():.0f}")

    # cause-specific discrimination of the baseline echo model (OOF risk on full cohort, 5-fold)
    typ=pd.Series("none",index=C.index)
    typ.loc[cases.index]=cases.hf_type.values
    C["hf_type"]=typ.values
    y=C.event.astype(int).values; oof=np.full(len(C),np.nan)
    for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(C,y):
        mdl=fit_cox(C.iloc[a],COLS); oof[b]=risk(mdl,C.iloc[b],COLS)
    C["risk_oof"]=oof
    T=C.time.values
    ev_pef=(C.hf_type=="HFpEF").astype(int).values   # HFrEF/unclassified-HF censored at their time
    ev_ref=(C.hf_type=="HFrEF").astype(int).values
    def boot_c(ev):
        pt=concordance_index(T,-oof,ev); rng=np.random.default_rng(0); n=len(C); bs=[]
        for _ in range(1000):
            idx=rng.integers(0,n,n)
            if ev[idx].sum()<2: continue
            bs.append(concordance_index(T[idx],-oof[idx],ev[idx]))
        return pt,np.percentile(bs,2.5),np.percentile(bs,97.5)
    log("\n  Cause-specific discrimination of the baseline echo model (clinical+echo-2), "
        "OOF on full cohort:")
    for lab,ev in [("incident HFpEF",ev_pef),("incident HFrEF",ev_ref)]:
        pt,lo,hi=boot_c(ev)
        log(f"    {lab:16s} C-index={pt:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  "
            f"(n={len(C)}, {lab.split()[-1]} events={int(ev.sum())})")
    log(f"\n  mean model risk (OOF partial hazard): HFpEF cases {C[C.hf_type=='HFpEF'].risk_oof.mean():.3f} "
        f"| HFrEF cases {C[C.hf_type=='HFrEF'].risk_oof.mean():.3f} | non-cases {C[C.event==0].risk_oof.mean():.3f}")
    cases[["subject_id","hf_dx_time","lvef_at_dx","hf_type","e2_lvef"]].to_csv(
        "C:/Users/jeane/projects/echo_traj_hf/abstract/hf_cases_pef_ref.csv",index=False)
    log("  wrote hf_cases_pef_ref.csv"); log("DONE a3.")

if __name__=="__main__": main()
