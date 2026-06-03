# -*- coding: utf-8 -*-
"""
Hardening for the echo->incident-HF forecasting result:
  A) patient-level held-out test + CALIBRATION of 1-yr risk
  B) COMPETING-RISK of death: cause-specific Cox + Aalen-Johansen HF cumulative incidence
     by model risk tertile (death as the competing event)
  C) CANCER subgroup: snapshot vs clinical, blanking-90 forecasting test, CIF figure
Reuses echo-2 snapshot features (BASE+E2) from train_hf.
"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, AalenJohansenFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_hf import BASE, E2, cv_cindex

HOSP="C:/Users/jeane/OneDrive - UHN/Documents/mimiciv_3_1/physionet.org/files/mimiciv/3.1/hosp"
COLS=BASE+E2
OUT="../out"


def is_hf(c): c=str(c).upper(); return c.startswith("I50") or c.startswith("428")


def recompute_timing(C):
    """gap_hf (days echo2->first HF admit), gap_death, fu_end days per patient."""
    adm=pd.read_csv(os.path.join(HOSP,"admissions.csv.gz"),usecols=["subject_id","hadm_id","admittime","dischtime"])
    adm["admittime"]=pd.to_datetime(adm.admittime); adm["dischtime"]=pd.to_datetime(adm.dischtime)
    dx=pd.read_csv(os.path.join(HOSP,"diagnoses_icd.csv.gz"),usecols=["subject_id","hadm_id","icd_code"])
    hf=dx[dx.icd_code.map(is_hf)].merge(adm[["hadm_id","admittime"]],on="hadm_id",how="left")
    first_hf=hf.groupby("subject_id").admittime.min()
    last_contact=adm.groupby("subject_id").dischtime.max()
    pat=pd.read_csv(os.path.join(HOSP,"patients.csv.gz"),usecols=["subject_id","dod"]); pat["dod"]=pd.to_datetime(pat.dod,errors="coerce")
    dod=pat.set_index("subject_id").dod
    C=C.copy()
    C["gap_hf"]=[(first_hf.get(s,pd.NaT)-t).days if pd.notna(first_hf.get(s,pd.NaT)) else np.nan for s,t in zip(C.subject_id,C.echo2_time)]
    C["gap_death"]=[(dod.get(s,pd.NaT)-t).days if pd.notna(dod.get(s,pd.NaT)) else np.nan for s,t in zip(C.subject_id,C.echo2_time)]
    C["fu_end"]=[(max([x for x in [last_contact.get(s,pd.NaT),dod.get(s,pd.NaT)] if pd.notna(x)],default=pd.NaT)-t).days for s,t in zip(C.subject_id,C.echo2_time)]
    return C


def fit_cox(tr, cols, pen=0.05):
    imp=SimpleImputer(strategy="median",keep_empty_features=True).fit(tr[cols])
    A=imp.transform(tr[cols]); keep=np.nanstd(A,axis=0)>1e-8; A=A[:,keep]
    sc=StandardScaler().fit(A); names=[f"f{i}" for i in range(int(keep.sum()))]
    df=pd.DataFrame(sc.transform(A),columns=names); df["T"]=tr["time"].values; df["E"]=tr["event"].values
    cph=CoxPHFitter(penalizer=pen).fit(df,"T","E")
    return cph,imp,sc,keep,names


def risk_1yr(cph,imp,sc,keep,names,df,cols,t=365.0):
    A=sc.transform(imp.transform(df[cols])[:,keep]); X=pd.DataFrame(A,columns=names)
    sf=cph.predict_survival_function(X,times=[t]); return 1.0-sf.values.ravel()


def main():
    os.makedirs(OUT,exist_ok=True)
    logf=open(os.path.join(OUT,"hardening.log"),"a",encoding="utf-8")
    def log(*a):
        m=" ".join(str(x) for x in a); sys.stdout.buffer.write((m+"\n").encode("ascii","replace")); logf.write(m+"\n")
    C=pd.read_csv("../data/cohort.csv", parse_dates=["echo2_time"])

    # ---------- A) held-out test + calibration ----------
    rng=np.random.default_rng(7); subs=C.subject_id.unique(); rng.shuffle(subs)
    test_ids=set(subs[:int(0.3*len(subs))])
    tr=C[~C.subject_id.isin(test_ids)]; te=C[C.subject_id.isin(test_ids)]
    cph,imp,sc,keep,names=fit_cox(tr,COLS)
    rte=risk_1yr(cph,imp,sc,keep,names,te,COLS)
    cidx=concordance_index(te["time"],-rte,te["event"])
    log("="*66); log("A) HELD-OUT TEST (patient-level 70/30) + CALIBRATION")
    log(f"  train {len(tr)} / test {len(te)} (events {int(te.event.sum())}) | test C-index = {cidx:.3f}")
    # calibration: decile bins of predicted 1yr risk, observed = 1 - KM(365)
    q=np.quantile(rte,np.linspace(0,1,11)); q[-1]+=1e-9; b=np.clip(np.digitize(rte,q[1:-1]),0,9)
    pred=[]; obs=[]
    for i in range(10):
        m=b==i
        if m.sum()<20: continue
        kmf=KaplanMeierFitter().fit(te["time"].values[m],te["event"].values[m])
        try: surv=float(kmf.predict(365.0))
        except Exception: surv=np.nan
        pred.append(rte[m].mean()); obs.append(1-surv)
    pred=np.array(pred); obs=np.array(obs)
    slope=np.polyfit(pred,obs,1)[0] if len(pred)>2 else np.nan
    log(f"  calibration: slope {slope:.2f} (ideal 1.0); predicted-vs-observed deciles plotted")
    fig,ax=plt.subplots(figsize=(5,5)); ax.plot([0,max(pred.max(),obs.max())*1.1]*1,[0,max(pred.max(),obs.max())*1.1],ls="--",c="grey")
    ax.plot(pred,obs,"o-",c="#1f6fb2"); ax.set_xlabel("Predicted 1-yr HF risk"); ax.set_ylabel("Observed (KM) 1-yr HF")
    ax.set_title(f"Calibration (held-out, C={cidx:.3f}, slope={slope:.2f})"); fig.tight_layout()
    fig.savefig(os.path.join(OUT,"fig_calibration.png"),dpi=160); plt.close(fig)

    # ---------- B) competing risk (death) ----------
    C=recompute_timing(C)
    H=365.0
    et=[]; tt=[]
    for _,r in C.iterrows():
        gh,gd,fe=r.gap_hf,r.gap_death,r.fu_end
        if pd.notna(gh) and 0<gh<=H: et.append(1); tt.append(gh)              # HF
        elif pd.notna(gd) and 0<gd<=H: et.append(2); tt.append(gd)            # death w/o HF first
        else: et.append(0); tt.append(min(fe if pd.notna(fe) else H,H))      # censored
    C["etype"]=et; C["ctime"]=np.clip(tt,1,H)
    nhf=int((C.etype==1).sum()); ndth=int((C.etype==2).sum())
    log("="*66); log("B) COMPETING RISK (death as competing event), horizon 365d")
    log(f"  HF events {nhf} | death-without-HF (competing) {ndth} | censored {int((C.etype==0).sum())}")
    # OOF risk tertiles (5-fold) for CIF separation
    from sklearn.model_selection import StratifiedKFold
    oof=np.full(len(C),np.nan); y=(C.etype==1).astype(int).values
    for trc,vac in StratifiedKFold(5,shuffle=True,random_state=0).split(C,y):
        cph2,imp2,sc2,keep2,names2=fit_cox(C.iloc[trc].assign(event=(C.iloc[trc].etype==1).astype(int),time=C.iloc[trc].ctime),COLS)
        oof[vac]=risk_1yr(cph2,imp2,sc2,keep2,names2,C.iloc[vac],COLS)
    C["risk_oof"]=oof; tert=pd.qcut(C.risk_oof,3,labels=["low","mid","high"])
    fig,ax=plt.subplots(figsize=(6,4.6))
    for lab,col in [("low","#2ca02c"),("mid","#d1721f"),("high","#d62728")]:
        m=tert==lab; aj=AalenJohansenFitter()
        aj.fit(C.ctime[m],C.etype[m],event_of_interest=1)
        cif=aj.cumulative_density_; ax.plot(cif.index/365.0,cif.iloc[:,0],label=f"{lab}-risk (n={m.sum()})",color=col)
    ax.set_xlabel("Years from echo-2"); ax.set_ylabel("HF cumulative incidence (death as competing risk)")
    ax.set_title("Aalen-Johansen HF incidence by echo risk tertile"); ax.legend(fontsize=8); ax.set_xlim(0,0.95)
    fig.tight_layout(); fig.savefig(os.path.join(OUT,"fig_cif_tertile.png"),dpi=160); plt.close(fig)
    hi=C[tert=="high"]; lo=C[tert=="low"]
    log(f"  1-yr HF CIF: high-risk tertile {(hi.etype==1).mean():.3f} vs low {(lo.etype==1).mean():.3f}")

    # ---------- C) cancer subgroup ----------
    ca=C[C.cancer==1].copy()
    log("="*66); log(f"C) CANCER subgroup: n={len(ca)} | HF events {int((ca.etype==1).sum())}")
    ca_lab=ca.assign(event=(ca.etype==1).astype(int),time=ca.ctime)
    log(f"  echo snapshot C-index = {np.nanmean(cv_cindex(ca_lab,COLS,repeats=8)):.3f} | clinical = {np.nanmean(cv_cindex(ca_lab,BASE,repeats=8)):.3f}")
    # blanking-90 in cancer
    cab=ca[~((ca.gap_hf>0)&(ca.gap_hf<=90))].copy()
    ev=[1 if (pd.notna(g) and 90<g<=365) else 0 for g in cab.gap_hf]; tm=[g if (pd.notna(g) and 90<g<=365) else min(fe if pd.notna(fe) else 365,365) for g,fe in zip(cab.gap_hf,cab.fu_end)]
    cab=cab.assign(event=ev,time=tm); cab=cab[cab.time>91]
    log(f"  blanking-90 (HF emerges 3+ mo later): n={len(cab)} events={int(sum(ev))} | echo C = {np.nanmean(cv_cindex(cab,COLS,repeats=8)):.3f}")
    # cancer CIF by tertile
    ct=pd.qcut(ca.risk_oof,3,labels=["low","mid","high"])
    fig,ax=plt.subplots(figsize=(6,4.6))
    for lab,col in [("low","#2ca02c"),("mid","#d1721f"),("high","#d62728")]:
        m=ct==lab; aj=AalenJohansenFitter(); aj.fit(ca.ctime[m],ca.etype[m],event_of_interest=1)
        cif=aj.cumulative_density_; ax.plot(cif.index/365.0,cif.iloc[:,0],label=f"{lab} (n={m.sum()})",color=col)
    ax.set_xlabel("Years from echo-2"); ax.set_ylabel("HF cumulative incidence"); ax.set_title("CANCER subgroup: HF incidence by echo risk tertile"); ax.legend(fontsize=8); ax.set_xlim(0,0.95)
    fig.tight_layout(); fig.savefig(os.path.join(OUT,"fig_cancer_cif.png"),dpi=160); plt.close(fig)
    log("\nDone. Figures: fig_calibration / fig_cif_tertile / fig_cancer_cif.")


if __name__=="__main__":
    main()
