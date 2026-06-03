# -*- coding: utf-8 -*-
"""
Pivot MIMIC-IV-ECHO v1.0 structured-measurement (long, 28M rows) to a per-STUDY wide table
of key echo measurements. One row per echo study (measurement_id) with subject_id + datetime.

Numeric measures parsed to float; categorical severities mapped to an ordinal 0–4 scale.
Restrict to TTE (the surveillance-relevant transthoracic studies).
Writes data/studies_wide.csv.
"""
import re
import numpy as np, pandas as pd

SRC = "C:/Users/jeane/Downloads/structured-measurement.csv.gz"
NUM = ["lvef", "lvef_3d", "biplane_lvef", "lvedd", "la_dimen", "lv_wall_thickness",
       "septal_thickness", "inf_lat_thickness", "mv_peak_e", "mv_e_decel", "av_pk_vel",
       "body_surface_area", "resting_sbp", "resting_dbp", "resting_hr"]
CAT = ["rv_function", "rv_chamber_size", "mitral_regurg", "tricuspid_regurg",
       "aortic_regurg", "phtn_severity"]
KEYS = set(NUM + CAT)


def sev(x):
    if not isinstance(x, str):
        return np.nan
    s = x.lower()
    if "severe" in s: return 4.0
    if "moder" in s: return 3.0
    if "mild" in s: return 2.0
    if "trace" in s or "trivial" in s: return 1.0
    if "normal" in s or "none" in s or "no " in s: return 0.0
    return np.nan


def num(x):
    if not isinstance(x, str):
        return np.nan
    m = re.search(r"-?\d+\.?\d*", x)
    return float(m.group()) if m else np.nan


def main():
    meta = {}        # measurement_id -> (subject_id, datetime, test_type)
    vals = {}        # measurement_id -> {measurement: result}
    n = 0
    for ch in pd.read_csv(SRC, usecols=["subject_id", "measurement_id", "measurement_datetime",
              "test_type", "measurement", "result"], chunksize=3_000_000, dtype=str):
        ch = ch[(ch.test_type == "tte") & ch.measurement.isin(KEYS)]
        for sid, mid, dt, meas, res in zip(ch.subject_id, ch.measurement_id, ch.measurement_datetime,
                                           ch.measurement, ch.result):
            if mid not in meta:
                meta[mid] = (sid, dt)
            vals.setdefault(mid, {})[meas] = res
        n += 1
        print(f"  chunk {n} | studies so far {len(meta)}", flush=True)
    rows = []
    for mid, (sid, dt) in meta.items():
        v = vals[mid]
        r = {"measurement_id": mid, "subject_id": int(sid), "datetime": dt}
        for k in NUM:
            r[k] = num(v.get(k))
        for k in CAT:
            r[k] = sev(v.get(k))
        rows.append(r)
    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df.datetime, errors="coerce")
    df = df.dropna(subset=["datetime"]).sort_values(["subject_id", "datetime"])
    print(f"\nstudies_wide: {len(df)} TTE studies | {df.subject_id.nunique()} patients")
    print(f"  lvef fill {df.lvef.notna().mean():.2f} (median {df.lvef.median():.0f}); "
          f"lvedd {df.lvedd.notna().mean():.2f}; mv_peak_e {df.mv_peak_e.notna().mean():.2f}")
    df.to_csv("../data/studies_wide.csv", index=False)
    print("wrote ../data/studies_wide.csv")


if __name__ == "__main__":
    main()
