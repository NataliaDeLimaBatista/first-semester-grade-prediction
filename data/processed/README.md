# Derived files kept on the local machine

Run `python -m src.figures` from the Code directory to recreate the baseline files. Run `python -m src.nonlinear` next for the additional predictions. The zero-based `row_id` matches original row order and is never a feature.

- `cleaned.csv` preserves all source rows and fields after parsing and trimming headers. It contains later information and must stay outside modeling.
- `development.csv` contains six enrollment predictors and the response for the training rows only.
- `iqr_flags.csv` lists a row for each flagged value and its fences. The positive-only screen is separate.
- `oof_predictions.csv` contains the observed grade and one held-out validation prediction per reference specification per development student.
- `development_predictions.csv` holds the median and set A and B predictions for every method on the same development rows. The selected settings used validation scores from these folds.
- `ablation_predictions.csv` pairs six full and reduced predictions per development student. Rebuild with `python -m src.ablation` after the baseline and nonlinear stages.
- `sensitivity_predictions.csv` contains predictions from the positive-only fits. It includes only the 2,945 eligible development rows. Rebuild with `python -m src.sensitivity`.
- `influence.csv` contains OLS B diagnostics from the development fit. A missing Cook distance at unit leverage is deliberate.
- `test_primary.csv` contains 885 rows with observed grades and predictions from the ten locked specifications fitted on all development students.
- `test_sensitivity.csv` contains predictions from positive-only training on the 761 test students with positive grades. Both files stay local and are checked by `python -m src.holdout` on rerun.

The tracked assignment map in `config/partitions.csv` is paired with the original CSV checksum.
