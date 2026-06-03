# -*- coding: utf-8 -*-
"""
Forecasting-vs-detection test #1: BLANKING-PERIOD (landmark) sweep.

Concern: echo C=0.71 for "incident HF" may be DETECTING pre-clinical HF (echo done because
symptomatic; HF coded weeks later) rather than FORECASTING de-novo HF.

Test: require the HF event to occur in (echo2 + Δ, echo2 + 365d], and EXCLUDE patients coded
with HF within the first Δ days (those 'early' events are the ones most likely to be
detection-of-present). Sweep Δ ∈ {0, 30, 90, 180}. If the echo-2 snapshot C-index stays high
as Δ grows, the model forecasts HF that emerges MONTHS later (real lead time → forecasting).
If C collapses toward clinical/chance, the signal was concurrent → DETECTION (name it so).
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_hf import cv_cindex, BASE, E2

HOSP = "C:/Users/jeane/OneDrive - UHN/Documents/mimiciv_3_1/physionet.org/files/mimiciv/3.1/hosp"


def is_hf(c): c=str(c).upper(); return c.startswith("I50") or c.startswith("428")


def main():
    def log(*a):
        m=" ".join(str(x) for x in a); sys.stdout.buffer.write((m+"\n").encode("ascii","replace"))
    C=pd.read_csv("../data/cohort.csv", parse_dates=["echo2_time"])
    # recompute first-ever HF admit time + last contact + death per subject
    adm=pd.read_csv(os.path.join(HOSP,"admissions.csv.gz"),usecols=["subject_id","hadm_id","admittime","dischtime"])
    adm["admittime"]=pd.to_datetime(adm.admittime); adm["dischtime"]=pd.to_datetime(adm.dischtime)
    dx=pd.read_csv(os.path.join(HOSP,"diagnoses_icd.csv.gz"),usecols=["subject_id","hadm_id","icd_code"])
    hf=dx[dx.icd_code.map(is_hf)].merge(adm[["hadm_id","admittime"]],on="hadm_id",how="left")
    first_hf=hf.groupby("subject_id").admittime.min()
    last_contact=adm.groupby("subject_id").dischtime.max()
    pat=pd.read_csv(os.path.join(HOSP,"patients.csv.gz"),usecols=["subject_id","dod"]); pat["dod"]=pd.to_datetime(pat.dod,errors="coerce")
    dod=pat.set_index("subject_id").dod
    C["gap_hf"]=[ (first_hf.get(s,pd.NaT)-t).days if pd.notna(first_hf.get(s,pd.NaT)) else np.nan for s,t in zip(C.subject_id,C.echo2_time)]
    C["fu_end"]=[ (max([x for x in [last_contact.get(s,pd.NaT),dod.get(s,pd.NaT)] if pd.notna(x)],default=pd.NaT)-t).days for s,t in zip(C.subject_id,C.echo2_time)]

    log("Blanking sweep: echo-2 snapshot C-index for HF in (Δ, 365d], early-HF(<Δ) excluded")
    log(f"{'blank Δ(d)':>10} {'n':>7} {'events':>7} {'C-index':>9}")
    for delta in [0,30,90,180]:
        d=C.copy()
        # exclude early HF events (gap in (0, delta]) -> they are likely detection
        d=d[~((d.gap_hf>0)&(d.gap_hf<=delta))]
        # event = HF in (delta, 365]; else censored at min(fu_end,365)
        ev=[]; tt=[]
        for _,r in d.iterrows():
            g=r.gap_hf
            if pd.notna(g) and delta<g<=365:
                ev.append(1); tt.append(g)
            else:
                ev.append(0); tt.append(min(r.fu_end if pd.notna(r.fu_end) else 365,365))
        d=d.assign(event=ev,time=tt); d=d[d.time>delta+1]   # need follow-up beyond the blank
        if d.event.sum()<30:
            log(f"{delta:>10} {len(d):>7} {int(d.event.sum()):>7}   (too few)"); continue
        c=np.nanmean(cv_cindex(d,BASE+E2,repeats=8))
        cclin=np.nanmean(cv_cindex(d,BASE,repeats=8))
        log(f"{delta:>10} {len(d):>7} {int(d.event.sum()):>7}   echo={c:.3f}  (clinical={cclin:.3f})")
    log("\nINTERPRETATION: if echo C stays ~0.70 at Δ=90/180, the echo FORECASTS HF emerging "
        "months later (lead time) -> forecasting. If it collapses to ~clinical, it was DETECTION.")


if __name__=="__main__":
    main()
