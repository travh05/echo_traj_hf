# -*- coding: utf-8 -*-
"""Item 5 polish: roll the fragmented per-formulation drug names up to GENERIC agent with
DISTINCT patient counts (the per-name CSV splits DOXOrubicin/Doxorubicin/Liposomal etc.).
Re-reads prescriptions for the cancer subgroup and counts distinct patients per generic agent."""
import pandas as pd
HOSP="C:/Users/jeane/OneDrive - UHN/Documents/mimiciv_3_1/physionet.org/files/mimiciv/3.1/hosp"
OUT="C:/Users/jeane/projects/echo_traj_hf/abstract"
import importlib.util, sys
spec=importlib.util.spec_from_file_location("a5",OUT+"/a5_cancer_drugs.py")
a5=importlib.util.module_from_spec(spec); spec.loader.exec_module(a5)
def log(*a):
    m=" ".join(str(x) for x in a); print(m,flush=True); open(OUT+"/a5_drugs.log","a",encoding="utf-8").write(m+"\n")

C=pd.read_csv("C:/Users/jeane/projects/echo_traj_hf/data/cohort.csv",usecols=["subject_id","cancer","event"])
cancer_ids=set(C[C.cancer==1].subject_id.astype(int))
rows=[]
for ch in pd.read_csv(HOSP+"/prescriptions.csv.gz",usecols=["subject_id","drug"],chunksize=2_000_000):
    ch=ch[ch.subject_id.isin(cancer_ids)]
    if len(ch): rows.append(ch)
P=pd.concat(rows,ignore_index=True); P["drug"]=P.drug.astype(str)
cat_kw=P.drug.map(a5.categorize); P["category"]=[c for c,_ in cat_kw]; P["generic"]=[k for _,k in cat_kw]
F=P[P.category.notna()].copy()
roll=F.groupby(["category","generic"]).agg(distinct_patients=("subject_id","nunique"),
        prescriptions=("subject_id","size")).reset_index().sort_values(
        ["category","distinct_patients"],ascending=[True,False])
roll.to_csv(OUT+"/cancer_subgroup_chemo_by_generic.csv",index=False)
log("\n"+"="*78); log("ITEM 5 (generic rollup): distinct cancer-subgroup patients per GENERIC antineoplastic")
anthra=["doxorubicin","daunorubicin","epirubicin","idarubicin","mitoxantrone"]
ap=F[F.generic.isin(anthra)].subject_id.nunique()
log(f"  patients on any ANTHRACYCLINE/anthracenedione (cardiotoxic) = {ap}")
log(f"  patients on any flagged antineoplastic (cytotoxic+targeted+hormonal) = "
    f"{F[F.category.str.startswith('antineoplastic') | F.category.str.contains('hormonal')].subject_id.nunique()}")
for cat in ["antineoplastic_cytotoxic","antineoplastic_targeted_immuno","hormonal_antineoplastic","chemo_supportive"]:
    sub=roll[roll.category==cat]
    if not len(sub): continue
    log(f"\n  --- {cat} (top by distinct patients) ---")
    for _,r in sub.head(18).iterrows():
        log(f"      {r.generic:22s} patients={int(r.distinct_patients):4d}  rx={int(r.prescriptions):5d}")
log("\n  wrote cancer_subgroup_chemo_by_generic.csv")
