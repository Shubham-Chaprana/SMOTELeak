# Research log â€” Sprint 1
Reconstructed retrospectively from project conversation, supplied scripts and saved results; not a contemporaneous timestamped notebook.

- Established Python 3.13 virtual environment and pinned core scientific packages. Generated a 500:50 two-feature null dataset and visualized 450 SMOTE samples.
- Exploratory SVC used C=50, gamma=500, stratified split and decision scores; baseline AUC .4700, correct .4740, incorrect .8439 (reported terminal results). These are preliminary, not paper-aligned results.
- Inspected author source: corrected hyperparameters to C=500, gamma=50; adopted probability scores, unstratified split and source label ordering. Introduced explicit per-run seeds for reproducibility.
- Pilot: 40/40 successful comparisons, 48.05 seconds recorded; expected qualitative trend observed. Full run: 8,000 attempts, 7,900 successful, 100 recorded failures. No failed rows discarded from raw data.
- Sequential execution was inefficient. Stopped after 7,300 saved rows and resumed with six processes; recovery took 1099.51 seconds (18m 20s). Total runtime not precisely logged. Both backups matched all corresponding final records. Future experiments use small sequential and parallel pilots before full launch.
- Compared author archive with full results; condition-level statistics and plots stored in comparison directory. Original archive failure positions match; exact original exception unknown. See reproduction report for numerical agreement and limitations.
- Refactored into unified runner; three tests passed, fresh six-worker pilot matched all 40 archived scores exactly in Linux, complete checkpoint preserved. Windows smoke test subsequently passed; see Final Windows validation below. No full rerun required on current evidence.

### Final Windows validation

- Unified multiprocessing runner successfully validated on Windows with Python 3.13 and Intel Core Ultra 5 125H.
- Complete checkpoint containing 8,000 records detected and preserved without rerunning experiments.
- Fresh six-worker pilot completed all 40 comparisons in 13.2746 seconds, compared with 48.0526 seconds for the original sequential pilot.
- Measured pilot speedup: 3.62x, corresponding to a 72.4% runtime reduction.
- Parallel and sequential pilot raw CSV records matched exactly.
- Original-paper comparison metrics recalculated successfully.
- Final repository audit confirmed 8,000 experimental records, zero duplicate experiment keys and zero seed mismatches.
- Three automated tests passed during the sandbox pre-commit audit.


### Additional computational validation

- All 50 sequential and parallel pilot records matched exactly.
- Completed checkpoint recovery was successfully verified.
- No experimental records were recomputed during checkpoint recovery.

## Sprint 2 - Controlled extension

- Designed a fixed-test-set experiment with three pipelines,
  matched original training observations and matched SMOTE counts.
- Initial seed-42 experiment produced AUC inflation of 0.2835.
- Exploratory 10-seed pilot produced mean inflation of 0.3867.
- Eleven automated tests passed.
- Implemented deterministic multiprocessing and checkpoint recovery.
- Formal pilot completed 50 comparisons across five imbalance ratios.
- Sequential pilot runtime: 68.4875 seconds.
- Eight-worker pilot runtime: 12.9395 seconds.
- Observed pilot speedup: 5.29x.
- Sequential and parallel pilot records matched exactly.
- Completed checkpoint recovery verified without recomputation.
- Full experiment completed 1500 comparisons in 723.2494 seconds.
- Positive inflation observed in 1165 of 1200 imbalanced runs.
- All 12 imbalanced conditions had individual 95% confidence
  intervals entirely above zero.
- All 300 balanced negative controls produced zero inflation.
- Generated statistical summaries and three figures in PNG and SVG.
- Independent repository audit recalculated statistical results
  and confirmed exact pilot-to-full-run record equality.
- Pilot configuration was overwritten during checkpoint verification;
  original execution timing is preserved in the report and research log.
- Further synthetic experiments deferred to avoid scope expansion.
