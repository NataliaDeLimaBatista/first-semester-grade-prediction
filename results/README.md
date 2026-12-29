# Analysis outputs

All tables are in `tables/`. The raw UCI file is unchanged.

- `audit.json` reproduces the original file integrity checks. `validation.csv` and `data_dictionary.csv` document domain checks and field roles.
- `training_summary.csv` and `training_categories.csv` describe development rows only. The positive-only distribution uses its own quartiles.
- `cv_folds.csv` has five folds per model specification. `cv_summary.csv` reports equal-weight fold means, sample SDs and pooled errors.
- `oof_groups.csv` splits validation errors by program or grade group after prediction. Here signed error means prediction minus observation. In the residual plot the sign is reversed.
- `ols_coefficients.csv` gives standardized numeric coefficients and category effects relative to the first code per field. `influence_summary.csv` uses the full development fit for diagnostics only.

- `tuning_folds.csv` contains the 360 fold fits from both nonlinear searches on A and B. `tuning_selected.json` records the selected parameters and equal-weight mean MAE. Candidate numbers are local to each grid.
- `development_models.csv` compares all methods on A and B against the same training median. Overall scores average the five validation folds. Subgroup MAEs pool individual errors after prediction. These folds were also used for selection.
- `development_error_sizes.csv` counts validation errors of at most one point and over ten points after selection. The third column of counts gives the subset of large misses with a recorded zero.

## Admission-grade ablation

- `ablation_search.csv` contains the 180 reduced nonlinear fits. `ablation_selected.json` stores the settings selected independently for each reduced model. The original baseline files include the reduced OLS.
- `ablation_summary.csv` and `ablation_folds.csv` report errors in points and changes computed as without minus with admission grade. Positive changes favor retaining the field. The shift columns describe prediction changes, independent of error direction.
- `ablation_groups.csv` separates zero from positive grades only after fitting. Group MAEs weight all students in the group equally. The contribution columns reconcile to the overall mean of five fold differences. Within each fold, a group's contribution to the RMSE change is the sum of its squared-error changes divided by the full fold size and by the sum of both fold RMSEs.
- `ablation_forest_seeds.csv` records the additional fixed-fold, fixed-setting checks for seeds 43–52. Seed 42 remains the primary result. The repeats describe forest randomness on these data, not sampling uncertainty.

## Positive-outcome sensitivity

- `sensitivity_search.csv` records 540 fitting runs across the three input sets, two nonlinear methods, 18 settings and five folds. `sensitivity_selected.json` gives the minimum mean MAE selections.
- `sensitivity_folds.csv` and `sensitivity_summary.csv` compare the same positive validation rows under two training rules. All metrics average fold scores equally. Bias means prediction minus recorded grade. MAE reduction is original minus positive-only MAE.
- `sensitivity_refit.csv` separates the MAE change into two steps. First retrain with the primary settings on positive outcomes. Then select new settings from the same grid. This exploratory breakdown reuses the search results.
- `sensitivity_ablation.csv` repeats the matched admission-grade comparison after positive-only refitting. Positive differences favor keeping admission grade.

## Final test and error analysis

- `test_scores.csv` gives all ten specifications for all 885 test students (`primary`), the same fits on 761 positive outcomes (`primary_on_positive`) and models fitted on 2,945 positive development outcomes then evaluated on those same 761 students (`sensitivity`). Bias is prediction minus observation. Plotted residuals reverse that sign.
- `test_paired.csv` reports reference MAE minus comparison MAE. Each of 10,000 draws resamples students with replacement within program and uses identical rows for every method. Intervals condition on the fitted models and observed program sizes.
- `test_groups.csv` reports primary and sensitivity errors by degree program or recorded outcome. Each share uses the total absolute or squared error of that model and population as its denominator.
- `test_contributions.csv` breaks the difference in MAE and RMSE into contributions from the zero and positive groups. Adding both terms recovers the full test difference. Each RMSE term divides the group sum of squared-error differences by the total student count times the sum of the two overall RMSEs.
- `test_program_outcomes.csv` breaks down the primary test results by program and recorded outcome. Program totals repeat for each model and outcome. Use `n` for each subgroup and `n_test` for the full program. Test program sizes range from 2 to 153. The analysis of program 171 is exploratory.

All test metrics use raw predictions. Outcome groups are for diagnosis after scoring. The review of errors did not change model choices.

## Exploratory check of program influence

`program_influence.csv` uses the frozen primary test errors in `test_groups.csv`. For each reference and program, multiply the program's MAE difference (reference minus SVR B) by its size. Divide by 885 for its contribution in points, or by the total absolute error reduction across programs for its share of the net gain. A program can have a negative contribution. The remaining gain is the total reduction outside that program divided by the remaining number of students. Each of the 17 omissions leaves model fitting unchanged. The resulting ranges measure sensitivity to the observed mix of programs. They do not estimate uncertainty or transfer to a new program.
