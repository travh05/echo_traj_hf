# -*- coding: utf-8 -*-
"""
AHA abstract, ITEM 5: cancer/chemotherapy DRUGS actually coded in the cancer subgroup.
Cancer subgroup = P1 echo-HF-cohort patients with cancer flag (ICD C00-C97 / 140-208 / Z51.11).
Pulls MIMIC-IV hosp/prescriptions for those patients, counts drug names, and flags the
antineoplastic / hormonal / chemo-supportive agents. NOTE: troponin, BNP, etc. are LAB markers,
not drugs, and do not appear here. Writes two CSVs Dinesh can use.
"""
import numpy as np, pandas as pd
HOSP="C:/Users/jeane/OneDrive - UHN/Documents/mimiciv_3_1/physionet.org/files/mimiciv/3.1/hosp"
OUT="C:/Users/jeane/projects/echo_traj_hf/abstract"
def log(*a):
    m=" ".join(str(x) for x in a); print(m,flush=True); open(OUT+"/a5_drugs.log","a",encoding="utf-8").write(m+"\n")

# generic antineoplastic / hormonal / chemo-supportive name fragments (lowercase substring match)
CYTOTOXIC=["cyclophosphamide","ifosfamide","doxorubicin","liposomal doxorubicin","daunorubicin",
  "epirubicin","idarubicin","mitoxantrone","bleomycin","dactinomycin","mitomycin","cisplatin",
  "carboplatin","oxaliplatin","paclitaxel","docetaxel","cabazitaxel","vincristine","vinblastine",
  "vinorelbine","etoposide","teniposide","irinotecan","topotecan","fluorouracil","capecitabine",
  "gemcitabine","methotrexate","pemetrexed","cytarabine","fludarabine","cladribine","clofarabine",
  "nelarabine","pentostatin","dacarbazine","temozolomide","melphalan","busulfan","carmustine",
  "lomustine","chlorambucil","bendamustine","hydroxyurea","procarbazine","asparaginase",
  "pegaspargase","azacitidine","decitabine","thiotepa","streptozocin","trifluridine"]
TARGETED_IMMUNO=["rituximab","obinutuzumab","trastuzumab","pertuzumab","bevacizumab","cetuximab",
  "panitumumab","ramucirumab","brentuximab","gemtuzumab","blinatumomab","daratumumab","elotuzumab",
  "imatinib","dasatinib","nilotinib","bosutinib","ponatinib","erlotinib","gefitinib","afatinib",
  "osimertinib","crizotinib","alectinib","sorafenib","sunitinib","pazopanib","regorafenib",
  "cabozantinib","lenvatinib","vandetanib","everolimus","temsirolimus","bortezomib","carfilzomib",
  "ixazomib","lenalidomide","thalidomide","pomalidomide","ibrutinib","acalabrutinib","idelalisib",
  "venetoclax","ruxolitinib","midostaurin","vemurafenib","dabrafenib","trametinib","cobimetinib",
  "olaparib","niraparib","rucaparib","palbociclib","ribociclib","abemaciclib","nivolumab",
  "pembrolizumab","ipilimumab","atezolizumab","durvalumab","avelumab","cemiplimab","tretinoin",
  "arsenic trioxide","interferon alfa","aldesleukin"]
HORMONAL=["tamoxifen","toremifene","anastrozole","letrozole","exemestane","fulvestrant","leuprolide",
  "goserelin","triptorelin","degarelix","bicalutamide","flutamide","nilutamide","enzalutamide",
  "apalutamide","abiraterone","megestrol","estramustine","octreotide"]
SUPPORTIVE=["leucovorin","levoleucovorin","mesna","filgrastim","pegfilgrastim","sargramostim",
  "rasburicase","dexrazoxane","amifostine"]
CATS=[("antineoplastic_cytotoxic",CYTOTOXIC),("antineoplastic_targeted_immuno",TARGETED_IMMUNO),
      ("hormonal_antineoplastic",HORMONAL),("chemo_supportive",SUPPORTIVE)]

def categorize(name):
    n=str(name).lower()
    for cat,lst in CATS:
        for kw in lst:
            if kw in n: return cat,kw
    return None,None

def main():
    # cancer-subgroup patients (from the P1 cohort)
    C=pd.read_csv("C:/Users/jeane/projects/echo_traj_hf/data/cohort.csv",usecols=["subject_id","cancer"])
    cancer_ids=set(C[C.cancer==1].subject_id.astype(int))
    log("="*78); log("PROJECT 1  ITEM 5: cancer/chemo drugs coded in the cancer subgroup")
    log(f"  cancer-subgroup patients (P1 cohort, ICD-flagged) = {len(cancer_ids)}")

    rows=[]; total=0
    for ch in pd.read_csv(HOSP+"/prescriptions.csv.gz",usecols=["subject_id","drug"],
                          chunksize=2_000_000):
        total+=len(ch); ch=ch[ch.subject_id.isin(cancer_ids)]
        if len(ch): rows.append(ch)
    P=pd.concat(rows,ignore_index=True); P["drug"]=P.drug.astype(str)
    log(f"  scanned {total:,} prescription rows; {len(P):,} belong to cancer-subgroup patients "
        f"({P.subject_id.nunique()} distinct patients had >=1 prescription)")

    # per-drug counts (prescription rows + distinct patients)
    g=P.groupby("drug").agg(n_prescriptions=("subject_id","size"),
                            n_patients=("subject_id","nunique")).reset_index()
    cats=g.drug.map(categorize)
    g["category"]=[c for c,_ in cats]; g["matched_kw"]=[k for _,k in cats]
    g=g.sort_values("n_patients",ascending=False)
    g.to_csv(OUT+"/cancer_subgroup_all_drugs.csv",index=False)
    chemo=g[g.category.notna()].sort_values(["category","n_patients"],ascending=[True,False])
    chemo.to_csv(OUT+"/cancer_subgroup_chemo_drugs.csv",index=False)

    log(f"\n  distinct drug names total = {len(g)} | flagged antineoplastic/chemo-related = {len(chemo)}")
    log(f"  cancer-subgroup patients on >=1 flagged antineoplastic = "
        f"{P[P.drug.isin(chemo[chemo.category.str.startswith('antineoplastic')].drug)].subject_id.nunique()}")
    for cat,_ in CATS:
        sub=chemo[chemo.category==cat]
        if len(sub)==0: continue
        log(f"\n  --- {cat} ({len(sub)} drugs) ---")
        for _,r in sub.head(40).iterrows():
            log(f"      {r.drug[:46]:46s} patients={int(r.n_patients):4d}  rx={int(r.n_prescriptions):5d}  ({r.matched_kw})")
    log("\n  NOTE: troponin / BNP / NT-proBNP are LAB markers (labevents), not drugs - none appear here.")
    log(f"  wrote cancer_subgroup_all_drugs.csv ({len(g)} drugs) and cancer_subgroup_chemo_drugs.csv ({len(chemo)} drugs)")
    log("DONE a5.")

if __name__=="__main__": main()
