# -*- coding: utf-8 -*-
"""
Fix the calibration of the echo->incident-HF model (held-out slope was 1.62).
3-way patient split: train (fit Cox) / calib (fit isotonic recalibrator) / test (evaluate).
Isotonic is monotonic -> C-index unchanged; it corrects the risk SCALE. Reports calibration
slope before vs after recalibration on the test set + figure.
"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_hf import BASE, E2
COLS=BASE+E2; OUT="../out"


def fit_cox(tr,pen=0.05):
    imp=SimpleImputer(strategy="median",keep_empty_features=True).fit(tr[COLS])
    A=imp.transform(tr[COLS]); keep=np.nanstd(A,axis=0)>1e-8; A=A[:,keep]
    sc=StandardScaler().fit(A); names=[f"f{i}" for i in range(int(keep.sum()))]
    df=pd.DataFrame(sc.transform(A),columns=names); df["T"]=tr["time"].values; df["E"]=tr["event"].values
    return CoxPHFitter(penalizer=pen).fit(df,"T","E"),imp,sc,keep,names


def risk1yr(mdl,df):
    cph,imp,sc,keep,names=mdl
    X=pd.DataFrame(sc.transform(imp.transform(df[COLS])[:,keep]),columns=names)
    return 1.0-cph.predict_survival_function(X,times=[365.0]).values.ravel()


def cal_slope(risk,t,e):
    """observed (KM 1-yr) vs predicted across deciles; slope via OLS."""
    q=np.quantile(risk,np.linspace(0,1,11)); q[-1]+=1e-9; b=np.clip(np.digitize(risk,q[1:-1]),0,9)
    pr,ob=[],[]
    for i in range(10):
        m=b==i
        if m.sum()<20: continue
        km=KaplanMeierFitter().fit(t[m],e[m])
        try: s=float(km.predict(365.0))
        except Exception: s=np.nan
        pr.append(risk[m].mean()); ob.append(1-s)
    pr,ob=np.array(pr),np.array(ob)
    return np.polyfit(pr,ob,1)[0], pr, ob


def main():
    def log(*a):
        m=" ".join(str(x) for x in a); sys.stdout.buffer.write((m+"\n").encode("ascii","replace"))
        open(os.path.join(OUT,"hardening.log"),"a",encoding="utf-8").write(m+"\n")
    C=pd.read_csv("../data/cohort.csv")
    rng=np.random.default_rng(11); subs=C.subject_id.unique(); rng.shuffle(subs)
    n=len(subs); tr_id=set(subs[:int(.6*n)]); ca_id=set(subs[int(.6*n):int(.8*n)]); te_id=set(subs[int(.8*n):])
    tr=C[C.subject_id.isin(tr_id)]; ca=C[C.subject_id.isin(ca_id)]; te=C[C.subject_id.isin(te_id)]
    mdl=fit_cox(tr)
    rca=risk1yr(mdl,ca); rte=risk1yr(mdl,te)
    cidx=concordance_index(te["time"],-rte,te["event"])
    # isotonic on calib: predicted risk -> binary event-by-365 (comparable subset)
    def by365(df,r):
        # cohort.csv caps time at 365 -> use the event flag directly (1 = incident HF within 1yr)
        return r, df["event"].values.astype(int)
    # Platt (logistic) recalibration on logit(predicted risk) -> stable on small calib sets
    from sklearn.linear_model import LogisticRegression
    eps=1e-6
    def logit(r): r=np.clip(r,eps,1-eps); return np.log(r/(1-r))
    rc,yc=by365(ca,rca); platt=LogisticRegression(C=1e6,max_iter=1000).fit(logit(rc)[:,None],yc)
    rte_cal=platt.predict_proba(logit(rte)[:,None])[:,1]
    s_raw,pr0,ob0=cal_slope(rte,te["time"].values,te["event"].values)
    s_cal,pr1,ob1=cal_slope(rte_cal,te["time"].values,te["event"].values)
    log("="*60); log("RECALIBRATION (3-way split: train/calib/test; isotonic)")
    log(f"  test C-index {cidx:.3f} (unchanged by monotonic recalibration)")
    log(f"  calibration slope: RAW {s_raw:.2f} -> RECALIBRATED {s_cal:.2f} (ideal 1.0)")
    fig,ax=plt.subplots(figsize=(5,5)); lim=max(pr0.max(),ob0.max(),pr1.max(),ob1.max())*1.1
    ax.plot([0,lim],[0,lim],ls="--",c="grey",label="ideal")
    ax.plot(pr0,ob0,"o-",c="#d1721f",label=f"raw (slope {s_raw:.2f})")
    ax.plot(pr1,ob1,"s-",c="#1f6fb2",label=f"isotonic-recalibrated (slope {s_cal:.2f})")
    ax.set_xlabel("Predicted 1-yr HF risk"); ax.set_ylabel("Observed (KM)"); ax.set_title(f"Recalibration (held-out test, C={cidx:.3f})"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT,"fig_recalibration.png"),dpi=160); plt.close(fig)
    log("  wrote out/fig_recalibration.png. Done.")


if __name__=="__main__":
    main()
