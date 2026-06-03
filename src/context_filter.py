# -*- coding: utf-8 -*-
"""
Forecasting-vs-detection test #2: ASYMPTOMATIC-CONTEXT filter.

Exclude echo-2 done in a clearly *active cardiac* context — concurrent ELEVATED natriuretic
peptide or troponin within ±2 days (NT-proBNP>300 pg/mL, TnT>0.014, TnI>0.04 ng/mL). Patients
with normal or no such labs near the echo = the clean / likely-asymptomatic context. If the
echo-2 snapshot C-index for incident HF survives there, it forecasts in an asymptomatic
context (not reading an active-HF present).
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_hf import cv_cindex, BASE, E2

HOSP = "C:/Users/jeane/OneDrive - UHN/Documents/mimiciv_3_1/physionet.org/files/mimiciv/3.1/hosp"
NTBNP=50963; TNT=51003; TNI={51002,52642}
ITEMS={NTBNP,TNT}|TNI


def main():
    def log(*a):
        m=" ".join(str(x) for x in a); sys.stdout.buffer.write((m+"\n").encode("ascii","replace"))
    C=pd.read_csv("../data/cohort.csv", parse_dates=["echo2_time"])
    subs=set(C.subject_id)
    # scan labevents for the markers, cohort subjects only
    rows=[]
    for ch in pd.read_csv(os.path.join(HOSP,"labevents.csv.gz"),
              usecols=["subject_id","itemid","charttime","valuenum"], chunksize=5_000_000):
        ch=ch[ch.itemid.isin(ITEMS) & ch.subject_id.isin(subs)].dropna(subset=["valuenum"])
        if len(ch): rows.append(ch)
    lab=pd.concat(rows); lab["charttime"]=pd.to_datetime(lab.charttime,errors="coerce")
    log(f"marker labs for cohort: {len(lab)} ({lab.subject_id.nunique()} patients)")
    by=dict(tuple(lab.groupby("subject_id")))

    def active(sid, t):
        g=by.get(sid)
        if g is None: return False
        near=g[(g.charttime>=t-pd.Timedelta(days=2))&(g.charttime<=t+pd.Timedelta(days=2))]
        if len(near)==0: return False
        if ((near.itemid==NTBNP)&(near.valuenum>300)).any(): return True
        if ((near.itemid==TNT)&(near.valuenum>0.014)).any(): return True
        if ((near.itemid.isin(TNI))&(near.valuenum>0.04)).any(): return True
        return False
    C["active_cardiac"]=[active(s,t) for s,t in zip(C.subject_id,C.echo2_time)]
    clean=C[~C.active_cardiac].copy()
    log(f"\nfull cohort n={len(C)} events={int(C.event.sum())} | "
        f"active-cardiac-context (excluded) {int(C.active_cardiac.sum())} "
        f"({C.active_cardiac.mean():.2f}) | CLEAN n={len(clean)} events={int(clean.event.sum())}")
    log(f"\n  echo-2 snapshot C-index, FULL cohort     = {np.nanmean(cv_cindex(C,BASE+E2,repeats=8)):.3f}")
    log(f"  echo-2 snapshot C-index, CLEAN (asympt.)  = {np.nanmean(cv_cindex(clean,BASE+E2,repeats=8)):.3f}")
    log(f"  clinical-only C-index, CLEAN              = {np.nanmean(cv_cindex(clean,BASE,repeats=8)):.3f}")
    log("\nINTERPRETATION: if CLEAN ~ FULL, the echo forecasts incident HF even in an "
        "asymptomatic (normal-biomarker) context -> forecasting, not detection.")


if __name__=="__main__":
    main()
