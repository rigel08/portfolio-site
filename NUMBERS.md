# Where every number on the site comes from

Each number shown in `index.html` traces to a results file or README in one of the six project
folders under `~/Projects/`. Paths below are relative to that folder. Rounding follows the source.
Check this file again whenever a project's results change.

## Hero stats

| Number on site | Meaning | Source |
|---|---|---|
| 0.991 → 0.682 AUC | X-ray model, internal vs. external test (single model) | `xray-safety-audit/results/tables.md` (External validation, single model, ROC-AUC row); `xray-safety-audit/README.md` |
| 0.783, vs. 0.785 | Sepsis AUROC at hospital A: measurement-pattern-only vs. physiology-only | `sepsis-early-warning/results/shortcuts.md` (variants table, AUROC A); `sepsis-early-warning/README.md` |
| 0.93 → 0.11–0.36, 5 seeds | Pneumonia specificity, normal vs. border greyed | `pneumonia-xray-classifier/results/summary.md` (seed table: specificity mean 0.9316; shortcut table: spec_border_masked min 0.107, max 0.363); `pneumonia-xray-classifier/README.md` |

## L1 · ShortcutCheck (`pneumonia-xray-classifier`)

| Number on site | Source |
|---|---|
| 0.991 test ROC-AUC, mean of 5 seeds, SD 0.002 | `results/summary.md` (test_auc mean 0.9913, sd 0.0019) |
| Main model 0.988, 95% CI 0.980–0.996 | `results/runs/resnet18_seed42/metrics.json` (`test_ci95_at_chosen_threshold.auc` = [0.97992, 0.99553]); `docs/DETAILS.md` line 53 |
| n = 624 test images | `README.md` |
| Specificity 0.93 → 0.11–0.36 with border greyed, every seed | `results/summary.md` (shortcut tests table) |

## L2 · PolypShift (`polyp-segmentation`)

| Number on site | Source |
|---|---|
| 0.894 Dice, 95% CI 0.862–0.920 (Kvasir-SEG test, n = 100) | `README.md` results table; `results/summary.json` |
| 0.649 (0.598–0.699) on ETIS-Larib | `README.md` results table |
| 0.754 CVC-ColonDB, 0.806 CVC-ClinicDB (62) | `README.md` results table |
| "0.89 Dice at home" in the hook | `README.md` subtitle (rounded 0.894) |

## L3 · SecondSite (`xray-safety-audit`)

| Number on site | Source |
|---|---|
| ROC-AUC 0.991 → 0.682, external 95% CI 0.635–0.728 | `results/tables.md` (single model) |
| n = 624 internal, 484 external | `results/tables.md` (Data table) |
| Missed pneumonia 6 of 390 → 65 of 242 | `results/tables.md`; `README.md` |
| Calibration error 0.046 → 0.267 | `README.md` results table; `results/calibration.json` |
| Error-detection AUROC 0.561 (0.824 at home) | `README.md` results table; `results/uncertainty.json` |
| Border greying: home specificity 0.940 → 0.120 | `README.md` results table (Fragility row) |

## L4 · Twelve to One (`ecg-wearable-diagnosis`), final

Read on 2026-12-02 after training finished. "Lead I" means the hospital machine's Lead I, not a real watch recording.

| Number on site | Source |
|---|---|
| 12-lead macro AUROC 0.930, 95% CI 0.923–0.936 (3-seed ensemble) | `results/main_results.json` (`main.test.macro` = 0.92983, `macro_ci` = [0.92278, 0.93629], members s0–s2); `results/lead_ablation.json` (`configs.12.dedicated`); `README.md` |
| Published benchmark 0.930 | `README.md` (Strodthoff et al. 2021, resnet1d_wang) |
| n = 2158 test ECGs | `README.md`; `results/lead_ablation.json` (`n_test`) |
| 3 leads 0.918, 2 leads 0.898, Lead I 0.839 (models trained for those leads) | `results/lead_ablation.json` (`configs.{3,2,1-leadI}.dedicated.macro` = 0.918, 0.898, 0.839); `README.md` headline table |
| Hospital model handed a watch recording: 0.571 | `results/lead_ablation.json` (`configs.1-leadI.zero_out.macro`); `README.md` |
| Georgia (USA) external: 0.852 | `results/external_georgia.json` (`main_12lead.macro` = 0.8524; 4 classes, MI not evaluable); `README.md` |
| Inferior MI 0.940 → 0.756 (12 leads vs Lead I) | `results/TABLES.md` (condition table, inferior MI row); `README.md` |
| 3 seeds (ECG) in the Methods section | `README.md` (3 seeds for 12 leads, 2 leads and Lead I) |
| Figure `assets/ecg.png` | copy of `results/figures/watch_conditions.png` |

## L5 · Worried Doctors (`sepsis-early-warning`)

| Number on site | Source |
|---|---|
| AUROC 0.838, 95% CI 0.817–0.859 (hospital A) | `results/metrics.md` (LightGBM, internal test) |
| External 0.772 (0.760–0.786) (hospital B) | `results/metrics.md` (LightGBM, external) |
| 6 h ahead | `README.md` |
| 40,336 ICU stays | `README.md` (20,336 + 20,000) |
| 0.783 vs 0.785 (pattern-only vs physiology-only) | `results/shortcuts.md` |
| −0.071 vs −0.034 AUROC drop at hospital B | `results/paired_differences.md` (AUROC drop table) |
| False alerts +12–16% under routine-lab stress test | `README.md`; derived in `results/workflow_stress.md` (0.666 → 0.745 at A = +12%, 0.377 → 0.439 at B = +16%) |
| Removing the pattern features made the full model slightly better at B | `results/paired_differences.md` (external_B, (b) minus (a): AUROC +0.0054, utility +0.0139) |

## Shortcuts section

Only repeats numbers listed above: L1 border-greying 0.11–0.36, L3 border-greying 0.940 → 0.120,
the three drops (0.894 → 0.649, 0.991 → 0.682, 0.838 → 0.772), and the L5 numbers.

## Methods and skills

"Five seeds for the X-ray models": `pneumonia-xray-classifier/results/summary.md` and
`xray-safety-audit/README.md` ("Five seeds fixed in advance"). Libraries in Skills come from each
project's `requirements.txt` (plus `xray-safety-audit/Dockerfile`).

## L6: Before the Labels (`ecg-foundation-model`)
All from `ecg-foundation-model/README.md` and `results/label_efficiency.json` (mean of 3 seeds, 95% bootstrap CIs, PTB-XL fold 10, n = 2158):
- 12-lead, 1% labels: scratch 0.819, pretrained + fine-tune 0.846; paired gain +0.027 [+0.022, +0.033].
- 12-lead, 100% labels: scratch 0.929, fine-tune 0.933 (gain +0.004 [+0.002, +0.006]).
- Georgia, 1% labels: 0.788 vs 0.764.
- Lead I, 1% labels (171 ECGs): frozen encoder + logistic regression 0.798; scratch 0.767.
- Corpus: 70,244 ECGs (README title).
- Live demo (`demos/before-the-labels/`): library of 336 PTB-XL fold-10 ECGs (70 NORM, 70 MI, 70 STTC, 70 CD, 56 HYP), map of all 2,158 fold-10 ECGs.
  Average number of the 5 nearest library ECGs sharing the query's superclass: 1.84 (12 leads), 1.74 (Lead I only), 1.00 by chance.
  Source: `demos/before-the-labels/data/library.json` (`stats`), computed by `demos/tools/btl_export.py`, reproduced in the browser (`demos/parity/before_the_labels_browser.json`).
