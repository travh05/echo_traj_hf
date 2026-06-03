# -*- coding: utf-8 -*-
"""
Project-1 paper analyses: (1) calibration done right (standard slope = Cox coef of the linear
predictor on held-out; calibration curve; Brier at 1yr; baseline-hazard recalibration),
(2) feature importance (full-data Cox hazard ratios), (3) subgroup C-index by age/sex/EF.
"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_hf import BASE, E2, cv_cindex
COLS=BASE+E2; OUT="../out"
NICE={"e2_lvef":"LVEF","e2_lvedd":"LVEDD","e2_la_dimen":"LA dimension","e2_mv_peak_e":"MV E-wave",
      "e2_mv_e_decel":"E decel time","e2_rv_function":"RV function","e2_tricuspid_regurg":"TR severity",
      "e2_phtn_severity":"Pulm HTN","e2_lv_wall_thickness":"LV wall","e2_septal_thickness":"Septum",
      "e2_av_pk_vel":"AV peak vel","e2_rv_chamber_size":"RV size","e2_mitral_regurg":"MR severity",
      "age":"Age","male":"Male","cancer":"Cancer","e2_body_surface_area":"BSA","e2_resting_sbp":"SBP",
      "e2_resting_dbp":"DBP","e2_resting_hr":"HR"}


def fit_cox(tr,cols=COLS,pen=0.05):
    imp=SimpleImputer(strategy="median",keep_empty_features=True).fit(tr[cols])
    A=imp.transform(tr[cols]); keep=np.nanstd(A,0)>1e-8; A=A[:,keep]
    sc=StandardScaler().fit(A); kc=[c for c,k in zip(cols,keep) if k]
    df=pd.DataFrame(sc.transform(A),columns=kc); df["T"]=tr["time"].values; df["E"]=tr["event"].values
    return CoxPHFitter(penalizer=pen).fit(df,"T","E"),imp,sc,keep,kc


def main():
    def log(*a):
        m=" ".join(str(x) for x in a); sys.stdout.buffer.write((m+"\n").encode("ascii","replace")); open(os.path.join(OUT,"analysis_p1.log"),"a",encoding="utf-8").write(m+"\n")
    C=pd.read_csv("../data/cohort.csv")
    # ---- (1) calibration done right ----
    rng=np.random.default_rng(3); subs=C.subject_id.unique(); rng.shuffle(subs); te_id=set(subs[:int(.3*len(subs))])
    tr=C[~C.subject_id.isin(te_id)]; te=C[C.subject_id.isin(te_id)]
    cph,imp,sc,keep,kc=fit_cox(tr)
    Xte=pd.DataFrame(sc.transform(imp.transform(te[COLS])[:,keep]),columns=kc)
    lp=cph.predict_log_partial_hazard(Xte).values   # linear predictor
    # standard calibration slope = coef of Cox(outcome ~ lp) on held-out
    cal=pd.DataFrame({"lp":(lp-lp.mean())/lp.std(),"T":te["time"].values,"E":te["event"].values})
    slope=CoxPHFitter().fit(cal,"T","E").params_["lp"]   # ideal ~1 (here lp standardized -> compare to std of train lp)
    # recompute on RAW lp (slope vs 1.0): fit with raw lp
    cal2=pd.DataFrame({"lp":lp,"T":te["time"].values,"E":te["event"].values})
    slope_raw=CoxPHFitter().fit(cal2,"T","E").params_["lp"]
    cidx=concordance_index(te["time"],-lp,te["event"])
    # 1yr risk + calibration curve (quintiles) + Brier
    risk=1-cph.predict_survival_function(Xte,times=[365.0]).values.ravel()
    q=np.quantile(risk,np.linspace(0,1,6)); q[-1]+=1e-9; b=np.clip(np.digitize(risk,q[1:-1]),0,4)
    pr,ob=[],[]
    for i in range(5):
        m=b==i; km=KaplanMeierFitter().fit(te["time"].values[m],te["event"].values[m])
        try: s=float(km.predict(365.0))
        except Exception: s=np.nan
        pr.append(risk[m].mean()); ob.append(1-s)
    # Brier at 365 (ignore censored-before-365 without event)
    comp=(te["time"].values<=365)&(te["event"].values==1) | (te["time"].values>365)
    yb=((te["time"].values<=365)&(te["event"].values==1)).astype(float)[comp]; rb=risk[comp]
    brier=np.mean((rb-yb)**2)
    log("="*60); log("(1) CALIBRATION (held-out, standard definition)")
    log(f"  C-index {cidx:.3f} | calibration slope (Cox coef of raw LP) = {slope_raw:.2f} (ideal 1.0)")
    log(f"  Brier@1yr {brier:.3f} (lower better; prevalence-naive ref = p(1-p))")
    fig,ax=plt.subplots(figsize=(5,5)); lim=max(max(pr),max(ob))*1.1
    ax.plot([0,lim],[0,lim],ls="--",c="grey"); ax.plot(pr,ob,"o-",c="#1f6fb2")
    ax.set_xlabel("Predicted 1-yr HF risk"); ax.set_ylabel("Observed (KM)"); ax.set_title(f"Calibration (held-out; slope {slope_raw:.2f})")
    fig.tight_layout(); fig.savefig(os.path.join(OUT,"fig_calib_v2.png"),dpi=160); plt.close(fig)

    # ---- (2) feature importance: full-data Cox HRs ----
    full,imp2,sc2,keep2,kc2=fit_cox(C)
    s=full.summary.copy(); s["HR"]=np.exp(s["coef"]); s["absz"]=np.abs(s["z"])
    s=s.sort_values("absz",ascending=False)
    log("\n(2) TOP FEATURES (full-data Cox, standardized HR per 1 SD):")
    for i,(nm,row) in enumerate(s.head(10).iterrows()):
        # map fXX back? we used real col names kc2
        log(f"  {kc2[int(nm[1:])] if nm.startswith('f') and nm[1:].isdigit() else nm:18s} HR={row.HR:.2f} z={row.z:+.1f} p={row.p:.1e}")
    # since columns were renamed to real names in fit_cox, nm is already real:
    log("  (HR>1 raises HF hazard per +1 SD)")

    # ---- (3) subgroups ----
    log("\n(3) SUBGROUP C-index (echo-2 snapshot, cv):")
    for name,mask in [("age<70",C.age<70),("age>=70",C.age>=70),("male",C.male==1),("female",C.male==0),
                      ("EF>=50",pd.to_numeric(C.e2_lvef,errors='coerce')>=50),("EF<50",pd.to_numeric(C.e2_lvef,errors='coerce')<50)]:
        sub=C[mask]
        if sub.event.sum()<30: log(f"  {name:10s} n={len(sub)} ev={int(sub.event.sum())} (too few)"); continue
        log(f"  {name:10s} n={len(sub)} ev={int(sub.event.sum())} C={np.nanmean(cv_cindex(sub,COLS,repeats=6)):.3f}")
    log("Done.")


if __name__=="__main__":
    main()
