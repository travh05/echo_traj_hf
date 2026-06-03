# -*- coding: utf-8 -*-
"""
Build the serial-echo pair cohort + incident-HF endpoint (Project 1).

For each patient with >=2 TTE studies: echo-1 (first), echo-2 (second), deltas (echo2-echo1)
and interval. Index time = echo-2 datetime. Endpoint = INCIDENT HF hospitalization (ICD
I50.x / 428.x admission) strictly AFTER echo-2, within horizon. Artifact defenses:
  - EXCLUDE prevalent HF: drop patients whose first HF admission is <= echo-2 (not incident).
  - time-zero strictly at echo-2; outcome only counts HF admits with admittime > echo-2.
  - censoring at last hospital contact (last dischtime) or death; drop patients with no
    follow-up after echo-2.
Adds age/sex, cancer flag (ICD C00-C97 / 140-208 / Z51.11). Writes data/cohort.csv.
"""
import os, numpy as np, pandas as pd

HOSP = "C:/Users/jeane/OneDrive - UHN/Documents/mimiciv_3_1/physionet.org/files/mimiciv/3.1/hosp"
NUM = ["lvef", "lvedd", "la_dimen", "lv_wall_thickness", "septal_thickness", "mv_peak_e",
       "mv_e_decel", "av_pk_vel", "body_surface_area", "resting_sbp", "resting_dbp", "resting_hr"]
CAT = ["rv_function", "rv_chamber_size", "mitral_regurg", "tricuspid_regurg", "phtn_severity"]
FEATS = NUM + CAT
HORIZON_D = 365.0


def is_hf(code):
    c = str(code).upper()
    return c.startswith("I50") or c.startswith("428")


def is_cancer(code):
    c = str(code).upper()
    if c.startswith("Z5111"): return True
    if c[0] == "C" and len(c) >= 3 and c[1:3].isdigit(): return True            # ICD-10 C00-C97
    if c[:3].isdigit() and 140 <= int(c[:3]) <= 208: return True                # ICD-9 140-208
    return False


def main():
    sw = pd.read_csv("../data/studies_wide.csv", parse_dates=["datetime"])
    g = sw.groupby("subject_id")
    n2 = g.size()
    multi = n2[n2 >= 2].index
    print(f"patients with >=2 TTE: {len(multi)} (of {sw.subject_id.nunique()})")

    pairs = []
    for sid in multi:
        s = sw[sw.subject_id == sid].sort_values("datetime")
        e1, e2 = s.iloc[0], s.iloc[1]
        rec = {"subject_id": sid, "echo2_time": e2["datetime"],
               "interval_d": (e2["datetime"] - e1["datetime"]).total_seconds() / 86400,
               "n_studies": len(s)}
        for f in FEATS:
            rec[f"e2_{f}"] = e2[f]
            rec[f"d_{f}"] = (e2[f] - e1[f]) if pd.notna(e2[f]) and pd.notna(e1[f]) else np.nan
        pairs.append(rec)
    P = pd.DataFrame(pairs)
    P = P[P.interval_d >= 1]   # require a real interval (>=1 day between the two echoes)
    print(f"pairs with interval>=1d: {len(P)}")

    # --- HF admissions + admission timing ---
    adm = pd.read_csv(os.path.join(HOSP, "admissions.csv.gz"),
                      usecols=["subject_id", "hadm_id", "admittime", "dischtime"])
    adm["admittime"] = pd.to_datetime(adm.admittime); adm["dischtime"] = pd.to_datetime(adm.dischtime)
    dx = pd.read_csv(os.path.join(HOSP, "diagnoses_icd.csv.gz"), usecols=["subject_id", "hadm_id", "icd_code"])
    dx["hf"] = dx.icd_code.map(is_hf); dx["ca"] = dx.icd_code.map(is_cancer)
    hf_hadm = dx[dx.hf].merge(adm[["hadm_id", "admittime"]], on="hadm_id", how="left")
    first_hf = hf_hadm.groupby("subject_id").admittime.min()        # first-ever HF admit
    cancer_pts = set(dx[dx.ca].subject_id.unique())
    last_contact = adm.groupby("subject_id").dischtime.max()
    pat = pd.read_csv(os.path.join(HOSP, "patients.csv.gz"), usecols=["subject_id", "gender", "anchor_age", "dod"])
    pat["dod"] = pd.to_datetime(pat.dod, errors="coerce")
    pat = pat.set_index("subject_id")

    rows = []
    for _, r in P.iterrows():
        sid = r.subject_id; t0 = r.echo2_time
        fhf = first_hf.get(sid, pd.NaT)
        # prevalent HF (at/before echo-2) -> exclude
        if pd.notna(fhf) and fhf <= t0:
            continue
        # follow-up end = last discharge or death
        lc = last_contact.get(sid, pd.NaT); dod = pat.dod.get(sid, pd.NaT)
        fu_end = max([t for t in [lc, dod] if pd.notna(t)], default=pd.NaT)
        if pd.isna(fu_end) or (fu_end - t0).total_seconds() <= 0:
            continue                                              # no follow-up after echo-2
        # incident HF event
        if pd.notna(fhf) and fhf > t0:
            event = 1; time = (fhf - t0).total_seconds() / 86400
        else:
            event = 0; time = (fu_end - t0).total_seconds() / 86400
        # cap at horizon
        if time > HORIZON_D:
            event = 0; time = HORIZON_D
        if time < 1:
            continue
        rec = r.to_dict()
        rec["event"] = event; rec["time"] = time
        rec["age"] = pat.anchor_age.get(sid, np.nan)
        rec["male"] = 1 if str(pat.gender.get(sid, "")).upper().startswith("M") else 0
        rec["cancer"] = int(sid in cancer_pts)
        rows.append(rec)
    C = pd.DataFrame(rows)
    print(f"\nfinal incident-HF cohort: {len(C)} patients (prevalent-HF excluded)")
    print(f"  incident HF events within {int(HORIZON_D)}d: {int(C.event.sum())} ({C.event.mean():.3f})")
    print(f"  median follow-up {C.time.median():.0f}d | cancer patients {int(C.cancer.sum())} "
          f"(events {int(C[C.cancer==1].event.sum())})")
    C.to_csv("../data/cohort.csv", index=False)
    print("wrote ../data/cohort.csv")


if __name__ == "__main__":
    main()
