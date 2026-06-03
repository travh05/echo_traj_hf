# Echo → incident heart failure (MIMIC-IV-ECHO v1.0) — FINDINGS

**Two-part result.** **(1) STRONG POSITIVE (validated as FORECASTING):** a multi-parameter
structured echo predicts **1-year incident heart failure at C-index ≈ 0.71** — far beyond
clinical (+0.11) and LVEF alone (+0.13); holds in the **pre-registered cancer subgroup** (0.69),
in preserved-EF patients (0.69), in an **asymptomatic (normal-biomarker) context (0.72)**, and
for HF emerging **90–180 days later (0.69)** — i.e. genuine forecasting, not detection of
present-but-uncoded HF (see dedicated section). **(2) The pitched "trajectory > snapshot" novelty
FAILS its gate:** the echo1→echo2 trajectory does not beat the echo-2 snapshot (ΔC −0.001 to
−0.007, gate ≥0.03). The *latest* echo carries the signal.

## Data & cohort (all on disk — no download)
- **MIMIC-IV-ECHO v1.0 structured** (`structured-measurement.csv.gz`, Mar 2026 release):
  179,928 TTE studies / 85,292 patients; `lvef` + LVEDD, LA, wall thickness, E-wave/decel,
  AV peak velocity, RV function, regurg severities, resting BP/HR/BSA. (`src/build_studies.py`)
- **MIMIC-IV v3.1 hosp/icu** for the endpoint (incident HF = ICD I50.x/428.x admission;
  31,369 HF patients available) and age/sex/cancer. (`src/build_cohort.py`)
- **Cohort:** 35,022 patients have ≥2 TTE (41%); after **excluding prevalent HF**, **16,356
  patients / 1,544 incident-HF events (9.4%)** within 1 yr of echo-2; median follow-up 360 d.
  **Cancer subgroup: 5,293 patients / 494 events.**
- **Artifact defenses:** time-zero strictly at echo-2; only HF admits *after* echo-2 count;
  prevalent HF excluded; censored at last contact/death.

## Result (lifelines Cox, repeated stratified 5×10 CV, C-index)

| Cohort (events) | clinical | **echo-2 snapshot** | trajectory | traj − snapshot |
|---|---|---|---|---|
| Full (1,544) | 0.604 | **0.710** | 0.710 | −0.001 (gate ✗) |
| Cancer subgroup (494) | 0.597 | **0.693** | 0.685 | −0.007 (gate ✗) |
| LVEF≥50 sensitivity (891) | 0.613 | 0.693 | 0.692 | −0.001 (gate ✗) |

- echo-2 snapshot − clinical = **+0.106** (full), +0.096 (cancer), +0.080 (preserved-EF) — all
  10/10 repeats, p=0.002.
- **trajectory − snapshot ≤ 0** everywhere → trajectory novelty not supported.

## Validation of the positive
- **Leakage-clean:** proper joint `(time,event)` permutation null → C = **0.508**; real = 0.711.
  (A naive event-only shuffle gives a misleading 0.571 because it leaves a feature↔follow-up-time
  link — use the joint permutation.)
- **Multi-parameter, not just LVEF:** LVEF-alone C = **0.586**; full echo panel 0.711 (+0.125).
  The chamber/diastolic/Doppler measures carry most of the signal.
- Holds in **preserved-EF (≥50) patients (0.69)** → not merely "already has low EF"; the echo
  detects pre-clinical HF risk.

## Interpretation
- **The deliverable is the snapshot incident-HF predictor**, not the trajectory: a structured
  echo (esp. beyond LVEF) strongly stratifies 1-year incident HF, including in cancer patients —
  a real, well-powered, citable result on the new public MIMIC-IV-ECHO v1.0.
- **Trajectory ≯ snapshot — across both this slow (1-yr HF) endpoint and TrajEcho's acute (72h)
  endpoint.** This refines the EMBRACE Δ-lesson: a trajectory beats a *single early baseline*
  (EMBRACE TP1→TP2 for CTRCD), but **not the latest snapshot** — the most recent echo already
  reflects current state regardless of endpoint speed.

## Forecasting vs detection — the key validity threat, addressed head-on
Concern: "incident HF" is ICD-coded, so C=0.71 could be the echo *detecting* present-but-uncoded
HF (echo done because symptomatic) rather than *forecasting* de-novo HF. Two pre-specified tests:

1. **Blanking-period / landmark sweep** (`src/blanking_analysis.py`) — require HF to occur in
   `(echo2+Δ, +365d]`, excluding early (likely-detection) events:
   | Δ | n | events | echo C | clinical |
   |---|---|---|---|---|
   | 0 d | 15,799 | 1,530 | 0.712 | 0.605 |
   | 90 d | 11,104 | 793 | **0.692** | 0.603 |
   | 180 d | 9,779 | 451 | **0.687** | 0.613 |
   The echo still predicts HF emerging **3–6 months later** at ~0.69 (only −0.025 vs Δ=0). Pure
   detection would collapse toward clinical when concurrent events are removed; it does not.

2. **Asymptomatic-context filter** (`src/context_filter.py`) — exclude echo-2 with concurrent
   ELEVATED natriuretic peptide / troponin (±2 d; NT-proBNP>300, TnT>0.014, TnI>0.04). Clean
   (normal/no biomarker, likely-asymptomatic) cohort n=13,986 / 1,279 events:
   **echo C = 0.719 (vs full 0.711; clinical 0.601)** — *slightly higher* than the full cohort.

**Conclusion: this is FORECASTING, not detection.** The echo predicts incident HF in patients
with no biochemical sign of active cardiac stress, and predicts events emerging months out. A
small near-term detection component exists (the modest 0.712→0.687 blanking drop), but the bulk
is genuine lead-time forecasting.

## Hardening (held-out test, calibration, competing risk, cancer subgroup) — `src/hardening.py`
- **Held-out generalization:** patient-level 70/30 split, model locked on train → **test C-index
  = 0.731** (4,906 held-out patients / 502 events). No overfitting (≥ CV value).
- **Calibration:** discrimination is strong; calibration slope is **split-dependent and noisy**
  (1.62 on one 70/30 split, 1.16 on a 60/20/20 split — ~10 decile bins with few events each).
  Post-hoc recalibration tried (`src/recalibrate.py`): **Platt 1.16→1.32, isotonic 1.16→0.07** —
  neither cleanly improved the (noisy) decile-slope, and isotonic over-corrected on the small
  calibration set. **Honest status: calibration is moderate (~1.1–1.2 on the larger split); a
  deployable fix needs a censoring-aware recalibration (recalibrate the Cox baseline hazard) on
  a larger dedicated calibration set — a known mechanical step, not nailed by quick Platt/iso.**
  Discrimination (C-index) is the robust, validated claim. (`out/fig_calibration.png`,
  `out/fig_recalibration.png`)
- **Competing risk of death:** death is a *major* competing event — within 1 yr, **1,546 HF vs
  2,399 deaths-without-HF**. Accounting for death (Aalen-Johansen cumulative incidence), the
  echo risk tertiles still separate **1-yr HF incidence: high 0.175 vs low 0.039 (~4.5×)**. The
  Cox is the cause-specific hazard model; the AJ CIF is the competing-risk-adjusted incidence.
  (`out/fig_cif_tertile.png`)
- **Cancer subgroup (n=5,293 / 494 HF events):** echo C = **0.693** vs clinical 0.597; and the
  forecasting test holds — **blanking-90 C = 0.664** (HF emerging 3+ months later in cancer
  patients). CIF by risk tertile in `out/fig_cancer_cif.png`.

## Limitations
- Structured measurements only (GLS/strain inconsistent; a video-embedding trajectory is
  untested — AHA-2027). "Incident HF" is ICD-coded — but the forecasting-vs-detection section
  shows the signal survives blanking (≥90–180 d) and an asymptomatic-biomarker filter, so it is
  predominantly forecasting (small near-term detection component remains; report both).
  Single-center (BIDMC); ~5% PhysioNet hidden test set not used. Echo timing is irregular
  (acute/ED/outpatient mix), not protocolized surveillance.

## Files
- `src/build_studies.py` (pivot), `build_cohort.py` (pairs+endpoint), `train_hf.py` (Cox + gate).
- `data/studies_wide.csv`, `data/cohort.csv`; `out/run.log`.
