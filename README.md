# echo_traj_hf — Multiparameter echocardiography forecasts 1-year incident heart failure

Forecasting **new-onset heart failure** within one year from a single structured transthoracic
echocardiogram (TTE), and testing whether a model developed in non-cancer patients **transfers** to
a cardio-oncology population.

> ## ⚠️ Data is NOT included (PhysioNet DUA)
> This project is built on **credentialed** PhysioNet data — **MIMIC-IV-ECHO v1.0** (structured
> echo measurements, BIDMC) and **MIMIC-IV v3.1** (hosp module: admissions / diagnoses / patients).
> Per the PhysioNet Credentialed Health Data Use Agreement, **no patient-level data or
> patient-derived files are redistributed here** (cohort tables, IDs, etc. are git-ignored).
> To reproduce, obtain your own credentialed access at https://physionet.org and run the build
> scripts below.

## Design
- **Cohort:** single academic center (BIDMC); index echoes span ICU / ED / ward / outpatient, with
  the headline analysis restricted to the **outpatient (non-admission) subgroup**. One index echo per
  patient (patient-level splits throughout).
- **Outcome:** incident HF (ICD I50.x / 428.x) within 365 days, strictly after the index echo;
  prevalent HF excluded.
- **Model:** lifelines Cox PH (penalizer 0.05) on age + sex + 17 structured echo measures.
- **Cardio-oncology framing:** model is **developed in non-cancer patients only** (cancer removed as a
  feature) then applied frozen to the cancer subgroup = external transfer.

## Key results (aggregate)
- Outpatient non-cancer development: held-out **C = 0.75** [0.72–0.79]; the echo panel beats LVEF
  alone (+0.14) and clinical factors (+0.15).
- **Transfers to cancer patients it never saw: C = 0.73** [0.69–0.76] (no meaningful attenuation).
- HFrEF discriminated better than HFpEF (C ≈ 0.84 vs 0.71); serial echo *trajectory* adds nothing
  over the most recent study.

## Reproduce
```
python src/build_studies.py     # MIMIC-IV-ECHO long -> per-study wide
python src/build_cohort.py      # serial-echo pairs + incident-HF endpoint (leakage-safe)
python abstract/row1_outpatient.py   # outpatient-restricted develop->transfer analysis
python abstract/cancer_transfer.py   # full-cohort develop-in-non-cancer -> apply-to-cancer
```
Code + aggregate result logs are included; figures in `out/`.
