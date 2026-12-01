# Where every number on the site comes from

Each number shown in `index.html` traces to a results file or README in one of the five project
folders under `~/Projects/`. Paths below are relative to that folder. Rounding follows the source.
Check this file again whenever a project's results change, especially Level 4 (ECG), which was
still training when the site was built (2026-12-01).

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

## L4 · ECG (`ecg-wearable-diagnosis`), IN PROGRESS

Read on 2026-12-01 from files that were still being written by the training queue.

| Number on site | Source |
|---|---|
| 12-lead macro AUROC 0.929, 95% CI 0.921–0.935 | `results/main_results.json` (`main.test.macro` = 0.92853, `macro_ci` = [0.92133, 0.93522]); `results/TABLES.md` |
| Published benchmark 0.93 | `results/TABLES.md` (Core results, "Published" column) |
| Lead I only: 0.837–0.839 across 3 seeds | `results/runs/resnet1d_wang_L1-leadI_s{0,1,2}.json` (`test_macro_auc` 0.8387, 0.8373, 0.8393); `results/train_log.txt` DONE lines |
| Two leads: 0.896–0.897 across 3 seeds | `results/runs/resnet1d_wang_L2_s{0,1,2}.json` (`test_macro_auc` 0.8971, 0.8967, 0.8962); `results/train_log.txt` |
| 3 seeds (ECG) in the Methods section | the same run files (12-lead, Lead I and two-lead each have seeds 0–2) |
| Figure `assets/ecg.png` | copy of `results/figures/roc_main.png` |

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
