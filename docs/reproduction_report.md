# LeakBench â€” Sprint 1 reproduction report

## Scope and reference
DemircioÄŸlu, A. (2024). Applying oversampling before cross-validation will lead to high bias in radiomics. Scientific Reports. https://doi.org/10.1038/s41598-024-62585-z. Source: https://github.com/aydindemircioglu/ResamplingBias, `simulation/simulation.py` and `simulation/results.dump` in the supplied repository archive. This is an independent, source-aligned reproduction of the synthetic simulation, not the entire radiomics study. The journal and Zenodo copies were not independently verified in this closeout.

## Method
Two independent uniform(-1,1) features, identical class-conditional distributions, majority label 1. Majority sizes 100, 250, 500, 1000; minority-to-majority ratios 5â€“100% in steps of 5%; 100 repetitions each. RBF SVC C=500, gamma=50, probability=True, random_state=42. SMOTE k=5, seed 42; unstratified 80:20 holdout, seed 42. Correct: split then resample training. Incorrect: resample then split. Evaluate probability-based ROC-AUC. This is repeated holdout, not outer cross-validation. The incorrect pipeline changes the test population as well as permitting leakage; its gap is apparent inflation, not an isolated causal leakage effect.

## Results
8,000 attempts; 7,900 successful pairs in both archives; 100 failures at N=100, balance=5%. Our recorded errors concern insufficient minority neighbours; the original catches exceptions without recording causes. All seeds and unique experiment keys verified; both 7,300-row checkpoints match final records.

| Metric | Original | LeakBench | Condition-level MAE | RMSE |
|---|---:|---:|---:|---:|
| Correct AUC | .501790 | .499123 | .008799 | .012559 |
| Incorrect AUC | .642610 | .641785 | .006828 | .009212 |
| Apparent inflation | .140820 | .142663 | .009828 | .013877 |

Incorrect condition-mean Pearson r=.995480; inflation r=.989421. Correct r=-.003645 is not informative for near-flat chance-level curves. These are descriptive metrics over 79 valid conditions, not equivalence tests. Original and new repetitions are not paired by seed. At N=1000, 5% balance, our correct/incorrect means are .488993/.828842. Both experiments converge near chance at balance=100%.

## Differences and limitations
Original requirements: NumPy 1.24.3, scikit-learn 1.2.2, imbalanced-learn 0.10.1, pandas 2.0.2, matplotlib 3.7.1. Configured local versions: 2.3.5, 1.8.0, .14.1, 2.2.3, 3.10.8 respectively (local freeze remains authoritative). Original global RNG and 30 loky workers; ours explicit SeedSequence([42,N,balance,repetition]), initially sequential, then six workers. Independent samples and library changes can contribute to discrepancies; their individual effects were not measured. Original results are converted from the supplied archive; provenance hash recorded. Check upstream licensing before redistributing converted author data publicly. No claim of novelty or exact numerical replication.

## Validation and conclusion
Unified runner tested in Linux using spawn multiprocessing: three unit tests passed; all 40 fresh parallel pilot pairs exactly matched uploaded pilot scores; complete checkpoint detected without rewriting it. Full run not repeated; Windows execution of the unified runner was successfully validated using six workers, with all 40 pilot comparisons exactly matching the original sequential pilot records. Strong numerical and qualitative agreement supports successful independent reproduction of the synthetic simulation. Sprint 2 will hold original test observations fixed and match training counts to better isolate the effect of contaminated synthetic training data.

