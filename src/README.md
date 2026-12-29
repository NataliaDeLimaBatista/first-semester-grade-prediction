# Analysis modules

Run the commands below from the Code directory, with the Python environment activated. See ../README.md for environment setup and the complete execution sequence.

1. `python -m src.audit` verifies the release, validates the schema and split, and exports training summaries.
2. `python -m src.baselines` repeats the audit, generates fold predictions and runs influence diagnostics.
3. `python -m src.figures` runs both stages and updates the baseline plots and LaTeX tables.
4. `python -m src.nonlinear` reads the development file, checks the frozen membership and fits the prespecified grids for sets A and B.
5. `python -m src.model_results` checks selected scores against saved predictions, then renders the comparison tables and error-size chart.

6. `python -m src.ablation` retunes the reduced models, then pairs their predictions with previously saved OLS and full-model forecasts.
7. `python -m src.ablation_seeds` repeats the forest comparison with seeds 43–52 and the original folds. These exploratory runs cannot select a new model.
8. `python -m src.ablation_results` validates fold scores and produces the ablation tables and chart.

9. `python -m src.sensitivity` restricts the frozen folds to positive outcomes, repeats all three searches per nonlinear family and saves matched comparisons.
10. `python -m src.sensitivity_results` checks the positive predictions, separates refitting from retuning and generates Figure 6 and the associated tables.
11. `python -m src.freeze_models` checks the source, partitions and all 1,080 nonlinear grid fits across both populations. It verifies the existing lock before fitting ten specifications per population in memory. The lock stores the choices and test protocol. Reruns reject changes.
12. `python -m src.holdout` verifies the model lock, fits on development rows, predicts eligible final test students and computes paired comparisons. A rerun checks saved predictions before reporting results.
13. `python -m src.holdout_results` reads those predictions and generates the error breakdowns, Figure 7 and Tables 7–9. It makes no model changes.
14. `python -m src.program_influence` uses the published group sizes and MAEs to decompose the two gains for SVR B. Table 10 reports the exploratory averages after omitting one program at a time from scoring only.

The final test has been used. Later changes to the models would require a new independent evaluation.
