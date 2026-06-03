# -*- coding: utf-8 -*-
"""
DESCRIPTIVE cancer-type breakdown of the ROW-1 outpatient cancer subgroup (2,530 pts / 250 events).
Read-only; changes no analysis. Reproduces that exact subgroup (outpatient classifier + cancer flag),
pulls each patient's ICD cancer codes (C00-C97 / 140-208), and assigns each patient a dominant
category. Multi-code handling: count distinct 3-char cancer codes per category; assign the category
with the most; ties broken by priority (specific primary sites over 'Other'). Saves to CANCER_TYPES.log.
"""
import os, re, sys, numpy as np, pandas as pd
M="C:/Users/jeane/OneDrive - UHN/Documents/mimiciv_3_1/physionet.org/files/mimiciv/3.1"
COH="C:/Users/jeane/projects/echo_traj_hf/data/cohort.csv"
LOG="C:/Users/jeane/projects/echo_traj_hf/abstract/CANCER_TYPES.log"
_lf=open(LOG,"w",encoding="utf-8")
def log(*a):
    m=" ".join(str(x) for x in a); sys.stdout.buffer.write((m+"\n").encode("ascii","replace")); sys.stdout.flush()
    _lf.write(m+"\n"); _lf.flush()

PRIORITY=["Hematologic","Breast","Lung/thoracic","Gastrointestinal","Genitourinary","Gynecologic","Other/other solid"]
def cat(code):
    c=str(code).upper().strip()
    if c.startswith("C") and len(c)>=3 and c[1:3].isdigit():       # ICD-10 C00-C97
        n=int(c[1:3])
        if 81<=n<=96: return "Hematologic"           # lymphoma C81-86, C88, myeloma C90, leukemia C91-95, C96
        if n==50: return "Breast"
        if 33<=n<=34: return "Lung/thoracic"
        if 15<=n<=26: return "Gastrointestinal"
        if 60<=n<=68: return "Genitourinary"
        if 51<=n<=58: return "Gynecologic"
        if 0<=n<=97: return "Other/other solid"
        return None
    m=re.match(r"^(\d{3})",c)                                       # ICD-9 140-208
    if m:
        n=int(m.group(1))
        if 140<=n<=208:
            if 200<=n<=208: return "Hematologic"      # lymphoma 200-202, myeloma 203, leukemia 204-208
            if 174<=n<=175: return "Breast"
            if n==162: return "Lung/thoracic"
            if 150<=n<=159: return "Gastrointestinal"
            if 185<=n<=189: return "Genitourinary"
            if 179<=n<=184: return "Gynecologic"
            return "Other/other solid"
    return None

def classify_outside(C):
    subs=set(C.subject_id)
    adm=pd.read_csv(os.path.join(M,"hosp/admissions.csv.gz"),parse_dates=["admittime","dischtime","edregtime","edouttime"]); adm=adm[adm.subject_id.isin(subs)]
    icu=pd.read_csv(os.path.join(M,"icu/icustays.csv.gz"),parse_dates=["intime","outtime"]); icu=icu[icu.subject_id.isin(subs)]
    tr=pd.read_csv(os.path.join(M,"hosp/transfers.csv.gz"),parse_dates=["intime","outtime"]); tr=tr[tr.subject_id.isin(subs)]
    adm_by={s:g for s,g in adm.groupby("subject_id")}; icu_by={s:g for s,g in icu.groupby("subject_id")}; tr_by={s:g for s,g in tr.groupby("subject_id")}
    icu_cu=lambda cu: isinstance(cu,str) and (("intensive care" in cu.lower()) or "(icu)" in cu.lower() or "ccu" in cu.lower() or "cvicu" in cu.lower() or "micu" in cu.lower() or "sicu" in cu.lower())
    ed_cu =lambda cu: isinstance(cu,str) and "emergency" in cu.lower()
    out=[]
    for _,r in C.iterrows():
        s=r.subject_id; t=r.echo2_time; eicu=False
        if s in icu_by:
            g=icu_by[s]; eicu=bool(((g.intime<=t)&(t<=g.outtime)).any())
        am=None
        if s in adm_by:
            g=adm_by[s]; m=(g.admittime<=t)&(t<=g.dischtime)
            if m.any(): am=g[m].iloc[0]
        eed=bool(am is not None and pd.notna(am.edregtime) and pd.notna(am.edouttime) and (am.edregtime<=t<=am.edouttime))
        cu=None
        if s in tr_by:
            g=tr_by[s]; m=(g.intime<=t)&(t<g.outtime)
            if m.any(): cu=g[m].iloc[0].careunit
        if eicu or icu_cu(cu): lab="ICU"
        elif eed or ed_cu(cu): lab="ED"
        elif am is not None or cu is not None: lab="Ward"
        else: lab="Outside"
        out.append(lab=="Outside")
    return np.array(out)

def main():
    C=pd.read_csv(COH,parse_dates=["echo2_time"])
    mask=classify_outside(C)
    R=C[mask & (C.cancer==1)].copy()
    subs=set(R.subject_id); N=len(R)
    log("="*84); log(f"CANCER-TYPE breakdown -- ROW-1 outpatient cancer subgroup: n={N} patients ({int(R.event.sum())} HF events)"); log("="*84)
    log(f"  (reproduced from cohort.csv: outpatient classifier x cancer flag; matches 2,530: {'YES' if abs(N-2530)<=5 else 'NO ('+str(N)+')'})")

    dx=pd.read_csv(os.path.join(M,"hosp/diagnoses_icd.csv.gz"),usecols=["subject_id","icd_code","icd_version"])
    dx=dx[dx.subject_id.isin(subs)].copy()
    dx["cat"]=dx.icd_code.map(cat)
    cc=dx[dx.cat.notna()].copy()                                    # cancer codes only
    cc["code3"]=cc.icd_code.astype(str).str.upper().str[:3]

    # per-patient dominant category
    assign={}; multi=0
    for s,g in cc.groupby("subject_id"):
        per=g.drop_duplicates("code3").groupby("cat").size()        # distinct 3-char codes per category
        if (per>0).sum()>1: multi+=1
        best=sorted(per.index, key=lambda k:(-per[k], PRIORITY.index(k)))[0]
        assign[s]=best
    have_code=set(assign); no_code=subs-have_code                   # cancer-flagged but no C/140-208 code (e.g., Z51.11 chemo only)

    rows=[(c, sum(1 for v in assign.values() if v==c)) for c in PRIORITY]
    rows.append(("No tumor-site code (chemo-encounter / Z51.11 only)", len(no_code)))
    log("\n  CATEGORY                                                     n     % of "+str(N))
    log("  "+"-"*72)
    for c,n in rows:
        log(f"  {c:54s} {n:>5}   {100*n/N:>5.1f}%")
    log(f"\n  Patients with cancer codes spanning >1 category (assigned to most-frequent): {multi}")
    log(f"  Patients with a categorizable tumor-site code: {len(have_code)} ; flag-only (no site code): {len(no_code)}")

    # most common specific types (by # patients having that 3-char code)
    pt_per_code=cc.drop_duplicates(["subject_id","code3"]).groupby("code3").subject_id.nunique().sort_values(ascending=False)
    NAME={"C90":"Multiple myeloma","203":"Multiple myeloma","C50":"Breast","174":"Breast",
          "C34":"Lung (bronchus)","162":"Lung/bronchus","C61":"Prostate","185":"Prostate",
          "C18":"Colon","153":"Colon","C92":"Myeloid leukemia","205":"Myeloid leukemia",
          "C91":"Lymphoid leukemia","204":"Lymphoid leukemia","C85":"Non-Hodgkin lymphoma","202":"Non-Hodgkin lymphoma",
          "C82":"Follicular lymphoma","C83":"Non-Hodgkin lymphoma","200":"Lymphosarcoma/NHL","C25":"Pancreas","157":"Pancreas",
          "C67":"Bladder","188":"Bladder","C64":"Kidney","189":"Kidney","C22":"Liver","155":"Liver",
          "C44":"Skin (non-melanoma)","C43":"Melanoma","C77":"Secondary lymph-node mets","C78":"Secondary resp/GI mets",
          "C79":"Secondary mets, other","C80":"Unknown primary","196":"Secondary mets","197":"Secondary mets","199":"Unknown primary"}
    log("\n  MOST COMMON SPECIFIC CANCER CODES (by # of the {} patients with that 3-char ICD code):".format(N))
    for code,npat in pt_per_code.head(10).items():
        log(f"    {code:5s} {NAME.get(code,'(see ICD)'):26s} {npat:>4}  ({100*npat/N:.1f}%)")
    log("\n  NOTE: ICD-9 (numeric) and ICD-10 (C-prefix) codes both mapped via the same site categories;")
    log("  secondary-metastasis / unknown-primary codes (C77-C80 / 196-199) fall under 'Other/other solid'")
    log("  unless the patient also has a primary-site code (then assigned to the primary site).")
    log("="*84); _lf.close()

if __name__=="__main__":
    main()
