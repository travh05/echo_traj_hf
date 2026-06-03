# -*- coding: utf-8 -*-
"""
READ-ONLY population verification for the Project-1 cohort (echo_traj_hf). Determines, from the
actual cohort + MIMIC-IV source files, what care setting the patients/echoes are drawn from
(ICU vs ED vs ward vs outside-any-visit), via the hosp/ AND icu/ modules. Changes nothing.
Saves to COHORT_POPULATION.log.
"""
import os, sys, numpy as np, pandas as pd
M="C:/Users/jeane/OneDrive - UHN/Documents/mimiciv_3_1/physionet.org/files/mimiciv/3.1"
COH="C:/Users/jeane/projects/echo_traj_hf/data/cohort.csv"
LOG="C:/Users/jeane/projects/echo_traj_hf/COHORT_POPULATION.log"
_lf=open(LOG,"w",encoding="utf-8")
def log(*a):
    m=" ".join(str(x) for x in a); sys.stdout.buffer.write((m+"\n").encode("ascii","replace")); sys.stdout.flush()
    _lf.write(m+"\n"); _lf.flush()
def pc(n,d): return f"{n} ({100*n/d:.1f}%)"

def main():
    C=pd.read_csv(COH,parse_dates=["echo2_time"],usecols=["subject_id","echo2_time","age","male","event","time"])
    N=len(C); subs=set(C.subject_id)
    log("="*92); log(f"COHORT POPULATION VERIFICATION (read-only) -- n={N} patients (1 index echo each)"); log("="*92)

    adm=pd.read_csv(os.path.join(M,"hosp/admissions.csv.gz"),
        parse_dates=["admittime","dischtime","deathtime","edregtime","edouttime"])
    adm=adm[adm.subject_id.isin(subs)]
    icu=pd.read_csv(os.path.join(M,"icu/icustays.csv.gz"),parse_dates=["intime","outtime"])
    icu=icu[icu.subject_id.isin(subs)]
    tr=pd.read_csv(os.path.join(M,"hosp/transfers.csv.gz"),parse_dates=["intime","outtime"])
    tr=tr[tr.subject_id.isin(subs)]
    pat=pd.read_csv(os.path.join(M,"hosp/patients.csv.gz"),usecols=["subject_id","anchor_age","gender","dod"])
    pat["dod"]=pd.to_datetime(pat.dod,errors="coerce"); pat=pat[pat.subject_id.isin(subs)]

    adm_by={s:g for s,g in adm.groupby("subject_id")}
    icu_by={s:g for s,g in icu.groupby("subject_id")}
    tr_by ={s:g for s,g in tr.groupby("subject_id")}
    ever_icu_set=set(icu.subject_id.unique())
    dod_by=pat.set_index("subject_id").dod.to_dict()

    def is_icu_cu(cu):
        if not isinstance(cu,str): return False
        c=cu.lower(); return ("intensive care" in c) or "(icu)" in c or "ccu" in c or "cvicu" in c or "micu" in c or "sicu" in c
    def is_ed_cu(cu):
        return isinstance(cu,str) and "emergency" in cu.lower()

    loc={"ICU":0,"ED":0,"Ward / inpatient (non-ICU)":0,"Outside any recorded admission":0}
    ever_icu=0; in_adm=0; inhosp_death=0; death_1yr=0; cu_at_echo={}
    for _,r in C.iterrows():
        s=r.subject_id; t=r.echo2_time
        if s in ever_icu_set: ever_icu+=1
        # ICU at echo time (authoritative: icustays intervals)
        eicu=False
        if s in icu_by:
            g=icu_by[s]; eicu=bool(((g.intime<=t)&(t<=g.outtime)).any())
        # admission containing the echo
        am=None
        if s in adm_by:
            g=adm_by[s]; m=(g.admittime<=t)&(t<=g.dischtime)
            if m.any(): am=g[m].iloc[0]
        if am is not None:
            in_adm+=1
            if int(am.hospital_expire_flag)==1: inhosp_death+=1
        # ED at echo time (ED reg window OR transfer careunit Emergency)
        eed=False
        if am is not None and pd.notna(am.edregtime) and pd.notna(am.edouttime) and (am.edregtime<=t<=am.edouttime): eed=True
        cu=None
        if s in tr_by:
            g=tr_by[s]; m=(g.intime<=t)&(t<g.outtime)
            if m.any(): cu=g[m].iloc[0].careunit
        cu_at_echo[cu]=cu_at_echo.get(cu,0)+1
        # classify (priority ICU > ED > ward > outside)
        if eicu or is_icu_cu(cu): loc["ICU"]+=1
        elif eed or is_ed_cu(cu): loc["ED"]+=1
        elif am is not None or cu is not None: loc["Ward / inpatient (non-ICU)"]+=1
        else: loc["Outside any recorded admission"]+=1
        dd=dod_by.get(s)
        if pd.notna(dd) and (t< dd <= t+pd.Timedelta(days=365)): death_1yr+=1

    log("\n[1] WHERE THE ECHOES COME FROM (PhysioNet MIMIC-IV-ECHO v1.0 documentation):")
    log("    Quote: echocardiograms 'performed in the ICU and ED as well as studies obtained outside")
    log("    these settings'; records are 'matched to the MIMIC-IV Clinical Database', which is")
    log("    'composed solely of ED and ICU data'. Single center: Beth Israel Deaconess Medical Center")
    log("    (BIDMC), Boston; clinically-indicated transthoracic echos; structured measurements 2008-2022.")
    log("    => The underlying MIMIC-IV population is ANCHORED to ED-or-ICU encounters (not community/ambulatory).")

    log("\n[2] WHERE MY PATIENTS ACTUALLY ARE (linked via hosp/ + icu/ modules):")
    log(f"    Ever had an ICU stay (in icu/icustays.csv): {pc(ever_icu,N)}")
    log(f"    Index echo fell within a hospital admission (hosp/admissions): {pc(in_adm,N)}")
    log(f"    Index-echo CARE SETTING at echo time (priority ICU>ED>ward>outside):")
    for k,v in loc.items(): log(f"        {k:34s}: {pc(v,N)}")
    log(f"    Method: ICU = icu/icustays interval contains echo time; ED = admission ED-registration")
    log(f"    window OR transfers careunit 'Emergency'; ward = within an admission but not ICU/ED;")
    log(f"    outside = echo time not inside any recorded admission/transfer (the 'not associated with a")
    log(f"    clinical database visit' echoes the docs mention).")

    log("\n[3] OUTCOME ASCERTAINMENT:")
    log("    HF outcome (ICD I50.x / 428.x) was drawn from the HOSPITAL-WIDE module hosp/diagnoses_icd.csv.gz")
    log("    joined to hosp/admissions.csv.gz admit times (build_cohort.py); death from hosp/patients.dod.")
    log("    => HF outcomes are hospital-wide admission diagnoses, NOT ICU-specific.")

    log("\n[4] BASELINE CHARACTERISTICS:")
    log(f"    median age = {C.age.median():.0f} y  (IQR {C.age.quantile(.25):.0f}-{C.age.quantile(.75):.0f})")
    log(f"    male = {pc(int(C.male.sum()),N)}")
    log(f"    ever ICU stay = {pc(ever_icu,N)}")
    log(f"    1-year all-cause mortality after index echo = {pc(death_1yr,N)}")
    log(f"    in-hospital mortality (among the {in_adm} with echo during an admission) = {pc(inhosp_death,in_adm)}")
    log(f"    incident-HF events (1 yr) = {pc(int(C.event.sum()),N)}  [the modeled outcome]")

    # verdict
    icu_pct=100*loc["ICU"]/N; ed_pct=100*loc["ED"]/N; ward_pct=100*loc["Ward / inpatient (non-ICU)"]/N
    out_pct=100*loc["Outside any recorded admission"]/N; evericu_pct=100*ever_icu/N
    log("\n"+"="*92); log("VERDICT (one sentence):")
    log(f"  Echoes were performed across a hospital-wide MIMIC-IV (BIDMC) population that is anchored to")
    log(f"  ED/ICU encounters: at the index echo {icu_pct:.0f}% of patients were in an ICU, {ed_pct:.0f}% in the ED,")
    log(f"  {ward_pct:.0f}% on a non-ICU ward/inpatient, and {out_pct:.0f}% had the echo outside any recorded admission;")
    log(f"  {evericu_pct:.0f}% had an ICU stay at some point; HF outcomes were ascertained from hospital-wide")
    log(f"  admission diagnoses (hosp/diagnoses_icd I50.x), not ICU-specific.")
    log("="*92)

    # raw careunit-at-echo breakdown (transparency)
    log("\n[appendix] transfers careunit AT echo time (top 12; None = no transfer interval covers the echo):")
    for cu,c in sorted(cu_at_echo.items(),key=lambda x:-x[1])[:12]:
        log(f"    {str(cu):44s} {pc(c,N)}")
    _lf.close()

if __name__=="__main__":
    main()
