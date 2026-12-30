# Reproducing M1–M5

Run `python3 scripts/reproduce.py` from the repository root. No model downloads or external services are needed. The same command runs and verifies all 1,500 comparisons. It replaces its own files in `results/replay_m1_m5/` and `results/low_capacity/`. Checked-in results are read-only inputs to verification.

## What is measured

The main study uses the same FV Academic scores and event order for all policies. There are 82 normal and 226 defective MVTec AD test images. A smaller mix uses 80 items with 1, 4, 8 or 16 defects. Ten orders (42–51), five mixes, three layouts and three budgets give 450 runs per clock. Images recur across runs.

- `synthetic` draws service times from the [scenario settings](../configs/conveyor_experiment.json).
- `measured` reuses the recorded decode, score and M4 decision duration for the same item across all policies. This does not time M5 or a physical conveyor.
- M1 uses the score threshold. M2 adds an uncertainty band. M3 requests review after a missed primary deadline. M4 requests it for either reason. M5 checks time, available slots and risk before selecting a gate. A timely review consumes one of floor(batch size × quota fraction) slots. A review exit leaves manual inspection unresolved.

## Reading the results

| Thesis | File under results/replay_m1_m5 | Selection |
|---|---|---|
| 3.5 | model_routing.csv | tight_deadline, seed 42, each profile and policy |
| 3.6 | model_routing.csv | our_academic, rep-prefixed speeds, min/max across seeds 42–61 |
| 3.7 | model_routing.csv | our_academic, 2.5_5, 2.5_10 and 2.5_20, M4 |
| 3.9 | model_routing.csv | fusion0, tight_deadline and its 5% and 20% variants |
| 3.13 | synthetic_results.csv | full, order 42, nominal, tight_deadline and increased_processing, M3–M5 |
| 3.14 | synthetic_orders.csv | tight_deadline and quota variants, base M4 |
| 3.15 | measured_results.csv | full, order 42, tight_deadline, M3–M5 |
| 3.16 | synthetic_products.csv.gz | full, order 42, tight_deadline, positions 67 and 185 |

For the unsuffixed short-deadline scenario (10%, 30 slots), FV Academic M4 yields 1 missed defect, 37 false rejects and 30 review arrivals. M5 yields 2, 2 and 4 respectively. In the recorded-time replay M4 and M5 have identical exits.

Each [reference](reference) clock has 2,250 summary rows and 282,600 product rows. Open the gzip-compressed CSV files with a gzip reader. Compare `decision` (request), `commands`, `routing_reasons` (pipe-separated), slot counts, gate margins in seconds and `actual_output` (simulated exit). A blank command can accompany PASS. Count defective PASS exits as misses and normal REJECT exits as false rejects. ERROR is unscored. Paired differences and order summaries focus on M5 versus M3 or M4. Positive net_saved means fewer false rejects. Positive net_escapes means additional misses.

## Inputs and scope

The [split manifest](../results/mvtec_ad_split.json), [recorded scores](../results/phase6_final/scores.json), [validation scores](../results/literature_comparison/validation_scores.csv) and [frozen risk cutoffs](../configs/m5_policy.json) support the main replay. The original 165 normal validation items determine category-specific M5 cutoffs. No thresholds are fitted on replay.

[model_scores.csv](model_scores.csv) contains only MVTec IDs, scores and calibration bands for the other profiles. Empty scores remain unscored. In model_routing.csv, hyb, fusion and matched indicate Hybrid, FV Fusion and matched-crop FV Camera. Suffix 0 disables background suppression and 1 enables it. Video and fusionVideo rows replay scores from the dashboard for constructed clips, grouped by category. They simulate exits without any physical gate telemetry.

The replay checks the stored dashboard routing summaries and compares both sets of product records after decompression. It does not rerun model training, camera processing, frame selection or external-image inference. Raw images, videos, databases and model weights are excluded.

For the routing boundary tests, run `PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_m5.py'` in a POSIX shell.

## Additional 0% and 1% REVIEW study

The main command includes this study automatically. [Saved summaries and product logs](reference/low_capacity/) are available before replay. The script reuses the frozen FV Academic scores and settings. It preserves the original scenario name when generating service times. The additional outputs go to `results/low_capacity/`. No camera images, weights or new calibration are needed.

For each timing method the experiment runs 3 layouts × 2 quotas × 5 mixes × 10 orders. Every comparison includes M3, M4 and M5. The 308-item batch has 0 or 3 slots. Both quotas round down to zero for 80 items. The 600 additional comparisons are separate from the 900 standard comparisons.

- Tables 3.14a and 3.15a use `synthetic_results.csv` and `measured_results.csv` respectively. Filter to scenarios beginning with `tight_deadline`, mix `full` and order 42. Use missed_defects, false_rejects, requested_review_count and review_output_count.
- Table 3.14b uses `synthetic_orders.csv` for the same layout and mix, across orders 42–51. Positive net_saved means fewer false rejects for M5. Positive net_escapes means more defects passed.
- The two *_products.csv.gz logs each contain 113,040 policy outcomes. Match product_id within each scenario, mix and order. Use actual_output for comparisons, and routing_reasons to distinguish unavailable review from a missed gate.
