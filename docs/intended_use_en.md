# SIAA — Sentinel Medical AI · Intended Use Statement

Version 1.2.1 · Document revision 2026-12

## Intended use

Sentinel Medical AI is an **on-premise decision-support software** that analyses brain MRI studies and (a) flags studies that may contain an abnormality so that they can be **prioritised for radiologist review**, and (b) drafts a structured radiology report in Russian, Uzbek or English for the radiologist to edit and sign. It is a triage aid. It does not make a diagnosis and does not declare any study normal. Its validated function does not localise lesions; the one detector that marks and measures a region (restricted diffusion) is not validated and is switched off by default (see the limitations).

## Intended users

Licensed radiologists and physicians of the clinic in which the software is installed, working under the clinic's clinical governance; hospital IT staff for installation and administration. Not intended for patients or for non-medical users.

## Indications

- **Brain MRI** (adult routine brain protocols; axial T1, T1 with contrast, T2 and/or FLAIR series): prioritisation of studies for reading. This is the only validated indication.
- **Head CT**: there is no validated CT detector. By default (pending detectors disabled) a head CT is returned as "requires review" without AI output, with a note that no validated detector exists. Only when an administrator has enabled pending detectors and the model is installed is it routed to a public intracranial-hemorrhage classifier, whose output is marked *pending validation*; **no performance claim is made for CT**.
- Other modalities and body regions are outside the intended use; such studies are returned as "requires review".

## Contraindications and limitations

- **Not for stand-alone diagnosis, screening, or exclusion of disease.** A study with no AI flag has *not* been read as normal: about 1 in 10 abnormal studies in local validation was not flagged.
- **Not a normal certificate.** The detector panel only recognises the finding types it lists; any other pathology is invisible to it.
- The **brain tumor classifier** (glioma / meningioma / pituitary) is a public model with *pending* validation on the local population and is known to over-call tumors. Its flags — and its "no tumor" output — must not be used clinically without the radiologist's own reading.
- The **restricted-diffusion rule** (a fixed rule on the DWI and ADC images, not a trained model) marks regions that may be a recent infarct, with an outline, a volume and a size. Its validation is *pending*: the first local figures below were judged against report wording, on 16 infarcts, and no radiologist has checked the outlines. The outline is often smaller than the lesion. Its marks, its measurements and its "no region found" output must not be used to diagnose, to size or to exclude an infarct.
- **Unvalidated (pending and experimental) detectors are disabled by default; only an administrator can enable pending detectors, and every such change is recorded in the audit log.**
- The public ischemic-stroke classifier and the cerebral atrophy classifier are *experimental* and are not executed in whole-study analysis. Hemorrhage, white-matter disease and hydrocephalus detection are not implemented.
- Performance has **not** been established for: paediatric patients, post-operative or post-treatment brains, non-standard or non-axial protocols, studies with heavy motion or metal artefacts, scanner models absent from the local training data, or DICOM exports with missing header information.
- Not intended for time-critical decisions (e.g., acute stroke or hemorrhage rule-out).
- Report drafts, translations and *Ask AI* answers are produced by a local language model or by templates; they may contain errors and must be reviewed word by word before signing.
- The software has not been certified as a medical device by the Ministry of Health of the Republic of Uzbekistan or by any other regulatory body.

## Performance summary (validated detector only)

| Detector | Status | Metric | Value |
|---|---|---|---|
| Study triage — normal vs abnormal (local) | validated | Study-level sensitivity | **0.90** (118 of 131 abnormal studies flagged) |
| | | Study-level specificity | **0.47** (22 of 47 normal studies not flagged) |
| | | Accuracy | 0.79 |

**How it was measured.** The triage model (a ViT-B image classifier) was fine-tuned on brain MRI studies from a Tashkent hospital, with study-level labels derived from the hospital's own radiology reports, and tested on **178 held-out patients** (131 abnormal, 47 normal) not used in training — 890 axial slices, 5 central slices per study. For each study the abnormal-probabilities of the 5 slices are averaged and the study is flagged when the mean is ≥ 0.50 — the same protocol the software runs in production. Evaluation script: `scripts/eval_study_level.py`, results in `models/brain_triage_finetuned/study_level_eval.json` (evaluated 2026-11-09). A model release is blocked by the same script if it falls below sensitivity 0.85 or specificity 0.40. Note the small number of normal studies (47): the specificity estimate is imprecise (95% CI roughly 0.33–0.61). The labels are report-derived and applied at study level, not per-slice expert annotations. A radiologist-adjudicated pilot test set (see `pilot_evaluation_protocol_en.md`) is required to confirm these figures at each installation.

**Check on new patients (November 2026).** After this test the same model was scored with the same protocol on 518 further brain MRI studies (512 patients) from the same hospital, whose reports arrived later and which were used neither in training nor in the test above: sensitivity 0.91 (345 of 378 abnormal studies flagged; 95% CI 0.88–0.94), specificity 0.34 (47 of 140 normal studies not flagged; 95% CI 0.26–0.42). About 85% of all studies were flagged, and about 4 in 10 studies without a flag were abnormal. Detection differs by finding: atrophy and stroke are flagged much more often than normal studies, while small focal findings (white-matter lesions, cysts) are flagged about as often as normal studies — the model does not reliably detect them. Script: `scripts/eval_prospective.py`.

**The flag follows patient age.** In that check the normal reports came from younger patients (median age 29; no patient aged 60 or more had a normal report), and most abnormal reports described age-typical vascular or atrophic change. Patient age alone separated abnormal from normal reports as well as the model did (AUC 0.78 for both). Under the age of 40 the sensitivity was 0.78 (103 of 132) and the specificity 0.42 (46 of 110); from the age of 40 the flag was raised on almost every study whatever the report said (29 of 30 normal studies flagged). Between an abnormal and a normal study of patients of similar age (within 5 years) the model ranked the abnormal one higher in 62% of pairs. A flag in a patient aged 40 or more therefore carries little information by itself. Nor has the model been shown to single out findings that need a prompt read: of 46 studies whose report named one (a mass, a recent infarct, a haemorrhage, demyelination; provisional definition by report wording) 42 were flagged, but so were 396 of the other 472.

**Restricted-diffusion rule (pending): first local figures, not a validation.** On 541 brain MRI studies (534 patients) of the same hospital, with the wording of the report conclusion as the reference, the rule `dwi-rule-v3` marked 14 of the 16 studies whose report named a recent infarct (95% CI 0.64–0.97) and 46 of the 486 studies without a priority finding (9.5%; 95% CI 7.2–12.4%). It marked 1 of 18 old infarcts, and its marks did not follow age (15 of 229 studies under 40, 18 of 160 at 40–59, 12 of 92 from 60). It also marked 5 of 39 studies with another priority finding (haemorrhage, mass): restricted diffusion is not specific to infarct. The rule was fixed before these labels were read, but on the same studies, so the figures are more likely optimistic than conservative. The reference is a sentence in a report, not an outline: the location and the volume have not been evaluated at all. All studies come from one scanner family. Script: `scripts/eval_dwi_rule.py`.

No performance figures are claimed for the brain tumor classifier, for CT, or for report text quality. The figures above for the restricted-diffusion rule are a first measurement, not a performance claim.

## Responsibility statement

Sentinel Medical AI provides decision support only. **A qualified radiologist reads every study in full and signs every report; the signed report is the radiologist's professional act and responsibility.** AI output must never be the sole basis for a clinical decision. Radiologists are asked to report every suspected false or missed AI flag to the clinic's pilot lead so that the models can be validated and improved.

## Version and model identification

| Item | Identifier |
|---|---|
| Desktop application / AI server | 1.2.1 (shown on the login screen, status bar, `/health`, and every PDF) |
| Validated triage model | `models/brain_triage_finetuned` — `model.safetensors` SHA-256 `0d559766ce58…` (pinned in `MANIFEST.json`; the first 12 characters are shown in the app and printed on reports) |
| Brain tumor classifier (pending) | public Hugging Face model bundle; identity (name + SHA-256 fingerprint + status) shown with each result |
| Restricted-diffusion rule (pending) | built-in rule `dwi-rule-v3`, fingerprint `35bbe34a3ed4` (the SHA-256 of the rule's numbers; shown with each result) |
| Decision threshold | 0.50 (printed on every report) |
| Report language model | Gemma 3 via Ollama, local; template fallback |

Every result and every PDF carries the identities and validation status of the models that produced it, so any report can be traced to the exact model release.
