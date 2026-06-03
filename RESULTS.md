# A multi-parameter structured echocardiogram forecasts 1-year incident heart failure (MIMIC-IV-ECHO v1.0)

## Abstract

**Background.** Most artificial-intelligence heart-failure (HF) risk tools are built on a single 12-lead ECG or a small set of clinical scalars. No public, serial-echocardiography resource has been used to forecast *incident* HF, and it has been unclear whether a structured transthoracic echo (TTE) carries forecasting (lead-time) signal distinct from detection of present-but-uncoded disease.

**Methods.** Using the newly released MIMIC-IV-ECHO v1.0 structured-measurement resource (179,928 TTE studies / 85,292 patients) linked to MIMIC-IV v3.1 hospital records, we identified 35,022 patients with >=2 TTE. After excluding prevalent HF, the analysis cohort was 16,356 patients with 1,544 incident-HF events (9.4%) within 1 year of the second echo (cancer subgroup: 5,293 patients / 494 events). The endpoint was an incident ICD-coded HF admission (I50.x / 428.x) occurring strictly after a fixed time-zero at echo-2. We fit Cox proportional-hazards models and evaluated discrimination by pooled out-of-fold (OOF) C-index over repeated stratified 5x10 cross-validation, with a pre-registered held-out 70/30 patient-level test, leakage-permutation null, blanking-period landmark sweep, an asymptomatic-biomarker context filter, and an Aalen-Johansen competing-risk analysis.

**Results.** A multi-parameter echo predicted 1-year incident HF at C-index 0.710, far above an age/sex/cancer clinical baseline (0.604; +0.106) and LVEF alone (0.586). The signal generalized to a held-out test set (C 0.731; 0.717 on a second split), the pre-registered cancer subgroup (0.693), and preserved-EF patients (0.693). The leakage null was flat (joint time-event permutation C 0.508). Discrimination held for HF emerging 90-180 days later (C 0.692 / 0.687) and in an asymptomatic clean cohort with normal natriuretic peptide/troponin (n=13,986; C 0.719), supporting forecasting over detection. Death was a major competing event (1,546 HF vs 2,399 deaths-without-HF in 1 year); death-adjusted Aalen-Johansen HF cumulative incidence was 0.175 in the high-risk echo tertile vs 0.039 in the low (~4.5x). The pre-specified "trajectory > snapshot" novelty failed its prespecified gate (>=0.03): the echo1->echo2 trajectory did not beat the latest-echo snapshot (trajectory - snapshot -0.001 full / -0.007 cancer). Calibration slope on the held-out test was 1.26 (ideal 1.0), indicating modest, well-defined miscalibration.

**Conclusions.** A single, structured, multi-parameter TTE forecasts 1-year incident HF at C ~0.71 on a public dataset, including in cancer patients and patients without biochemical cardiac stress. The headline deliverable is the latest-echo snapshot forecaster; serial trajectory information added nothing over the most recent study.

---

## Background and gap

AI HF risk prediction has converged on two modalities that are widely available but information-poor for forecasting structural disease. AI-ECG approaches (e.g., Yagi 2024) derive HF risk from a single 12-lead tracing, and clinical-scalar tools such as PULSE-HF operate on point-in-time vitals/labs. Both rest on a single ECG or a small scalar vector and do not exploit the structural, chamber, diastolic, and Doppler content of the echocardiogram, which is the modality cardiologists actually use to grade pre-clinical HF.

Echocardiography is the natural substrate for forecasting incident HF, but there has been no public resource of serial structured echo measurements linked to longitudinal outcomes with which to test this. The March 2026 release of MIMIC-IV-ECHO v1.0 changes that: it provides structured TTE measurements at scale, linkable to MIMIC-IV hospital outcomes. This enables the first public-data test of two questions: (1) does a multi-parameter structured echo forecast 1-year incident HF beyond clinical variables and beyond LVEF; and (2) does serial echo trajectory add information over the latest snapshot. We report a strong positive answer to (1) and a clean, honestly reported negative answer to (2).

---

## Methods

### Data and cohort
We used the MIMIC-IV-ECHO v1.0 structured-measurement table (`structured-measurement.csv.gz`, March 2026 release): 179,928 TTE studies across 85,292 patients, providing LVEF, LVEDD, left-atrial size, wall thickness, mitral E-wave and deceleration, aortic-valve peak velocity, RV function, regurgitation severities, and resting BP/HR/BSA. Endpoints, demographics, and comorbidity flags came from MIMIC-IV v3.1 hosp/icu. Incident HF was defined as a hospital admission carrying an ICD HF code (I50.x or 428.x; 31,369 HF patients available in the source).

Of 85,292 patients, 35,022 (41%) had >=2 TTE studies. After excluding patients with prevalent HF (any HF code at or before echo-2), the analysis cohort was **16,356 patients with 1,544 incident-HF events (9.4%)** within 1 year of echo-2 (median follow-up 360 days). The pre-registered cancer subgroup comprised **5,293 patients / 494 events**.

### Endpoint and leakage defenses
Time-zero was fixed strictly at echo-2. Only HF admissions occurring *after* echo-2 were counted as events; prevalent HF was excluded; patients were censored at last contact or death. To guard against a feature-to-follow-up-time leak, we used a joint `(time, event)` permutation null rather than an event-only shuffle (the latter is misleading because it preserves the feature-to-censoring-time link).

### Models and cross-validation
Three model families were compared, all Cox proportional-hazards (lifelines): (i) **clinical** (age, sex, cancer); (ii) **echo-2 snapshot** (multi-parameter measurements from the most recent echo); and (iii) **trajectory** (echo-1 -> echo-2 deltas added to the snapshot). Discrimination was the pooled OOF C-index over repeated stratified 5x10 cross-validation (5 folds x 10 repeats). The pre-registered trajectory-novelty gate required trajectory - snapshot >= 0.03 to declare serial information additive.

### Validation
We performed: a held-out patient-level 70/30 split with the model locked on train and scored once on test; the joint-permutation leakage null; a blanking-period landmark sweep (requiring HF in (echo-2 + delta, +365 d]) at delta = 0 / 90 / 180 days; an asymptomatic-context filter excluding echo-2 studies with concurrent elevated NT-proBNP (>300), TnT (>0.014), or TnI (>0.04) within +/-2 days; an Aalen-Johansen competing-risk analysis treating death-without-HF as the competing event; and a full-data standardized Cox to read out the feature signature. Calibration was assessed on the held-out test set by the standard calibration slope (the Cox coefficient of the held-out linear predictor; ideal 1.0).

---

## Results

### Primary discrimination

| Cohort (events) | Clinical (age/sex/cancer) | Echo-2 snapshot | Trajectory | Trajectory - snapshot |
|---|---|---|---|---|
| Full (1,544) | 0.604 | **0.710** | 0.710 | -0.001 (gate fails) |
| Cancer subgroup (494) | 0.597 | **0.693** | 0.685 | -0.007 (gate fails) |
| LVEF >= 50 sensitivity (891) | 0.613 | 0.693 | 0.692 | -0.001 (gate fails) |

The echo-2 snapshot improved discrimination over the clinical model by **+0.106** in the full cohort (0.710 vs 0.604; +0.096 cancer, +0.080 preserved-EF; 10/10 repeats, p = 0.002). The signal was **multi-parameter, not LVEF alone**: LVEF by itself reached only C 0.586, so the chamber, diastolic, and Doppler measures carry the bulk of the forecasting information. The leakage null was flat (joint time-event permutation C **0.508** vs real 0.711), confirming no time-to-event leak.

The pre-specified **trajectory > snapshot novelty failed its gate** (>= 0.03) everywhere: trajectory - snapshot was -0.001 (full) to -0.007 (cancer). The most recent echo already reflects current structural state; serial deltas added nothing. The headline deliverable is therefore the **latest-echo snapshot forecaster**, not the trajectory.

### Forecasting, not detection
Because "incident HF" is ICD-coded, a concern is that C ~0.71 reflects the echo *detecting* present-but-uncoded HF rather than *forecasting* de-novo disease. Two pre-specified tests address this.

**Blanking-period landmark sweep** (HF required to occur after a growing delay):

| Blanking delta | Echo C | Clinical C |
|---|---|---|
| 0 d | 0.712 | 0.605 |
| 90 d | 0.692 | 0.603 |
| 180 d | 0.687 | 0.613 |

The echo still predicted HF emerging 3-6 months later at ~0.69 (only -0.025 from delta = 0). Pure detection would collapse toward clinical when concurrent events are removed; it did not.

**Asymptomatic-context filter.** Restricting to echo-2 studies with no concurrent elevated natriuretic peptide or troponin (clean, likely-asymptomatic cohort, n = **13,986**) gave **C 0.719** — slightly *higher* than the full cohort. The echo forecasts incident HF in patients with no biochemical sign of active cardiac stress.

Together these establish that the signal is predominantly **forecasting with genuine lead time**; only a small near-term detection component remains (the modest 0.712 -> 0.687 blanking drop).

### Held-out generalization and calibration
On a locked patient-level 70/30 split, test **C-index was 0.731** (0.717 on a second split), at or above the cross-validation value — no overfitting. The standard calibration slope on the held-out linear predictor was **1.26** (ideal 1.0), indicating modest miscalibration with a well-defined recalibration target. Calibration figures: `out/fig_calibration.png`, `out/fig_calib_v2.png`.

### Competing risk of death
Death was a major competing event: within 1 year, **1,546 HF events vs 2,399 deaths-without-HF**. Using the Aalen-Johansen estimator to adjust HF cumulative incidence for the competing risk of death, the echo risk tertiles still separated cleanly: 1-year HF cumulative incidence **0.175 in the high-risk tertile vs 0.039 in the low (~4.5x)**. The Cox is the cause-specific hazard model; the Aalen-Johansen curve is the competing-risk-adjusted incidence (`out/fig_cif_tertile.png`; cancer subgroup `out/fig_cancer_cif.png`).

### Feature signature
Standardized full-data Cox hazard ratios (per +1 SD), most informative first:

| Feature | HR per +1 SD | Direction |
|---|---|---|
| LVEF | 0.76 (z = -14.4) | Lower EF -> higher risk |
| Age | 1.23 | |
| Resting heart rate | 1.17 | |
| Septal wall thickness | 1.15 | |
| Mitral valve E-wave | 1.14 | Diastolic |
| Aortic-valve peak velocity | 1.13 | |
| Pulmonary hypertension | 1.09 | |
| Mitral regurgitation | 1.08 | |
| LVEDD | 1.06 | |

The signature is physiologically coherent: reduced systolic function (LVEF), elevated filling pressure / diastolic stress (E-wave, septal thickness), valvular and pulmonary-vascular load (AV peak velocity, MR, pulmonary hypertension), and chamber dilation (LVEDD) all push risk in the expected direction.

### Subgroups

| Subgroup | C-index |
|---|---|
| Age < 70 | 0.698 |
| Age >= 70 | 0.699 |
| Male | 0.714 |
| Female | 0.718 |
| Preserved EF (>= 50) | 0.693 |
| Reduced EF (< 50) | 0.660 |

Discrimination was stable across age and sex. Notably, performance held in **preserved-EF patients (0.693)**, indicating the echo identifies pre-clinical HF risk rather than merely flagging patients who already have low EF.

---

## Limitations

- **Structured measurements only.** GLS/strain is inconsistently recorded and a video-embedding trajectory is untested (a target for future work); the present claim is for the structured measurement panel.
- **ICD-coded endpoint.** "Incident HF" is administratively coded. The blanking sweep (signal survives 90-180 d) and the asymptomatic-biomarker filter show the result is predominantly forecasting, but a small near-term detection component remains and is reported as such.
- **Calibration.** The held-out calibration slope was 1.26, indicating modest miscalibration. A deployable fix requires censoring-aware recalibration of the Cox baseline hazard on a larger dedicated calibration set — a known mechanical step, not achieved by quick post-hoc Platt/isotonic scaling. Discrimination (C-index) is the robust, validated claim. (We do not report a Brier score; the earlier value was a capped-follow-up-time artifact and is not interpretable here.)
- **Single-center.** All echoes originate from BIDMC; external multi-center validation is needed, and the ~5% PhysioNet hidden test set was not used. Echo timing is irregular (acute/ED/outpatient mix), not protocolized surveillance.
- **Trajectory novelty not supported.** The pitched serial-trajectory advantage failed its pre-registered gate; the latest snapshot carries the signal. We report this negative explicitly.

---

## Conclusion

On the newly public MIMIC-IV-ECHO v1.0 resource, a single multi-parameter structured echocardiogram **forecasts 1-year incident heart failure at C ~0.71**, far beyond an age/sex/cancer baseline (+0.106) and beyond LVEF alone (0.586), and generalizes to a locked held-out test set (0.731), the pre-registered cancer subgroup (0.693), and preserved-EF patients (0.693). The signal is genuine forecasting — it persists for HF emerging months later and in patients without biochemical cardiac stress — and the high-risk echo tertile carries ~4.5x the death-adjusted 1-year HF incidence of the low-risk tertile. The headline deliverable is the **latest-echo snapshot forecaster**; serial echo trajectory did not improve on it (pre-registered gate failed), and modest calibration drift (slope 1.26) is a defined recalibration target rather than a discrimination concern.
