# Predicting First-Semester Academic Performance

**Can enrollment data help predict university grades, and how much does the admission grade actually add?**

Natália De Lima Batista · Fudan University · CS30005.01 Data Mining · Fall 2026  
Course project presented on December 25, 2026. Further research planned.

## Research overview

This study evaluates whether nonlinear regression improves predictions of recorded first-semester grades and whether admission grade adds predictive information beyond other enrollment characteristics. The analysis uses a public dataset of 4,424 students across 17 degree programs at a Portuguese higher-education institution.

**Key findings**

- **19.8% lower test MAE** with RBF support vector regression (SVR) compared with ordinary least squares (OLS), on 885 held-out students.
- The additional predictive value of admission grade was small: approximately 0.01 grade points in MAE, with all three paired confidence intervals including zero.
- Recorded zeros and program-specific error patterns matter: a lower average error does not guarantee accurate predictions for every student.

<p align="center">
  <img src="reports/readme_figures/01-distributions.png" alt="Development distribution of recorded grades and age at enrollment" width="960">
</p>
<p align="center"><em>Development sample (n = 3,539). Grade histogram uses 0.5-point bins; age is counted in whole years. Recorded zeros and the upper IQR threshold are highlighted; observations were retained.</em></p>


## Study design

- **Outcome:** recorded first-semester grade, on a 0–20 scale.
- **Data audit:** 33 validation checks; no missing cells, exact duplicates, or rule violations. IQR screening flagged potential outliers without removing valid observations.
- **Partition:** 80% development (3,539 students); 20% final test (885 students), stratified by degree program, seed 42. Five-fold cross-validation was performed within development only.
- **Predictors:** set A contains admission grade and degree program. Set B also includes previous qualification grade and type, age at enrollment, and application mode.
- **Preprocessing:** one-hot encoding for categorical fields; Z-score standardization for numerical inputs in OLS and SVR. Transformations were fitted within each training fold.
- **Models:** training median, OLS, RBF SVR, and random forest regression. MAE is the primary metric; RMSE highlights large prediction errors.

## Final test results · December 23, 2026

I [fixed model choices on December 22](config/model_lock.json) after five-fold validation on 3,539 students. The table shows the final evaluation on 885 different students from the same 17 programs. Each student has equal weight. Grades range from 0 to 20.

<table align="center">
  <thead>
    <tr><th align="center">Method</th><th align="center">MAE</th><th align="center">RMSE</th><th align="center">Within 1 point</th><th align="center">Over 10 points off</th></tr>
  </thead>
  <tbody>
    <tr><td align="center">Training median</td><td align="center">2.636</td><td align="center">4.772</td><td align="center">426</td><td align="center">124</td></tr>
    <tr><td align="center">Linear regression B</td><td align="center">2.629</td><td align="center"><strong>3.967</strong></td><td align="center">307</td><td align="center">41</td></tr>
    <tr><td align="center">RBF SVR B</td><td align="center"><strong>2.110</strong></td><td align="center">4.082</td><td align="center">508</td><td align="center">92</td></tr>
    <tr><td align="center">Random forest B</td><td align="center">2.683</td><td align="center">4.004</td><td align="center">316</td><td align="center">46</td></tr>
  </tbody>
</table>


<p align="center">
  <img src="reports/readme_figures/02-test-performance.png" alt="Final test MAE and RMSE for the four models" width="960">
</p>
<p align="center"><em>Final test (n = 885). Lower is better for both metrics; SVR leads in MAE, OLS in RMSE.</em></p>

SVR reduced MAE by 0.519 points compared with linear regression (paired 95% interval 0.427 to 0.608). Of its 92 errors above ten points, 83 involved recorded zeros. The other nine were positive grades in program 171. This exploratory finding requires confirmation in another cohort. The forest had slightly higher MAE than either baseline. Both paired intervals comparing the forest with the baselines include zero.

<p align="center">
  <img src="reports/readme_figures/03-error-profile.png" alt="Number of students with prediction errors within one point or above ten points" width="960">
</p>
<p align="center"><em>Extreme errors matter: SVR has the most predictions within one point, but more large misses than OLS.</em></p>

An [exploratory program analysis](results/tables/program_influence.csv) kept all predictions fixed and omitted one program at a time from the average. SVR's advantage over OLS ranged from 0.464 to 0.546 points. Omitting program 171 reduced the improvement over the median from 0.526 to 0.190. The full sample of 885 remains the primary result. See the conclusions on page 11 of the report.

Removing admission grade increased test MAE by 0.0101 to 0.0146 points. Each interval includes zero. For the separate sensitivity analysis, training only on positive grades reduced the OLS–SVR MAE gap from 0.733 to 0.0095 on the same 761 positive test outcomes. Identifying that group requires a semester outcome, so the primary comparison includes everyone.

  - [Test scores](results/tables/test_scores.csv), [paired differences](results/tables/test_paired.csv), [error contributions](results/tables/test_contributions.csv) and [diagnostics by program](results/tables/test_program_outcomes.csv)
The course report, its LaTeX sources, and presentation slides are maintained separately from this code repository.

## Development results

- [Sensitivity comparison](results/tables/sensitivity_summary.csv), [refitting and retuning](results/tables/sensitivity_refit.csv) and [positive-grade ablation](results/tables/sensitivity_ablation.csv)
- [Admission-grade ablation](results/tables/ablation_summary.csv)
- [Development comparison](results/tables/development_models.csv), [hyperparameters](results/tables/tuning_selected.json) and [fold scores for each candidate](results/tables/tuning_folds.csv)
- [Analysis notebook](notebooks/01_audit_and_baselines.ipynb). An HTML copy can be generated using the instructions below.
- [Full data dictionary](results/tables/data_dictionary.csv) and [fold results](results/tables/cv_folds.csv)

<table align="center">
  <thead>
    <tr><th align="center">Development specification</th><th align="center">Mean MAE</th><th align="center">Mean RMSE</th></tr>
  </thead>
  <tbody>
    <tr><td align="center">Training median</td><td align="center">3.000</td><td align="center">5.195</td></tr>
    <tr><td align="center">OLS A, admission grade and program</td><td align="center">2.895</td><td align="center">4.353</td></tr>
    <tr><td align="center">RBF SVR A</td><td align="center">2.422</td><td align="center">4.567</td></tr>
    <tr><td align="center">Random forest A</td><td align="center">2.919</td><td align="center">4.382</td></tr>
    <tr><td align="center">OLS B, six enrollment predictors</td><td align="center">2.806</td><td align="center">4.243</td></tr>
    <tr><td align="center">RBF SVR B</td><td align="center">2.381</td><td align="center">4.452</td></tr>
    <tr><td align="center">Random forest B</td><td align="center">2.796</td><td align="center">4.244</td></tr>
    <tr><td align="center">OLS B without admission grade</td><td align="center">2.819</td><td align="center">4.260</td></tr>
    <tr><td align="center">RBF SVR B without admission grade</td><td align="center">2.391</td><td align="center">4.463</td></tr>
    <tr><td align="center">Random forest B without admission grade</td><td align="center">2.788</td><td align="center">4.248</td></tr>
  </tbody>
</table>


Each metric is an unweighted average of five validation-fold scores in grade points. A student's outcome appears in only one validation fold. SVR B had the lowest validation MAE, while OLS B had the lowest RMSE. The same five folds were used for model selection, so selected scores may be optimistic.

Removing only admission grade changed mean validation MAE by +0.0134, +0.0108 and −0.0072 points for OLS, SVR and random forest, respectively. The shifts use unrounded errors. The forest result persisted across ten exploratory seed reruns on the same students.

### What changed on positive grades?

I scored the same 2,945 positive validation grades in their original folds. The first column below retains zeros during training. The other two use only positive fitting grades. The middle column holds the original hyperparameters fixed to help explain the difference.

<table align="center">
  <thead>
    <tr><th align="center">Method</th><th align="center">Original MAE on positives</th><th align="center">Positive refit, fixed settings</th><th align="center">Positive refit, selected settings</th></tr>
  </thead>
  <tbody>
    <tr><td align="center">Median</td><td align="center">1.128</td><td align="center">1.093</td><td align="center">1.093</td></tr>
    <tr><td align="center">OLS B</td><td align="center">1.786</td><td align="center">0.942</td><td align="center">0.942</td></tr>
    <tr><td align="center">RBF SVR B</td><td align="center">1.099</td><td align="center">0.926</td><td align="center">0.920</td></tr>
    <tr><td align="center">Random forest B</td><td align="center">1.784</td><td align="center">0.943</td><td align="center">0.939</td></tr>
  </tbody>
</table>


<p align="center">
  <img src="reports/readme_figures/04-positive-sensitivity.png" alt="MAE of models before and after refitting on positive grades" width="960">
</p>
<p align="center"><em>Development sensitivity analysis: identical 2,945 positive validation outcomes, with different training populations and settings.</em></p>

The gap between OLS and SVR shrank from 0.686 to 0.022 grade points, computed before rounding. OLS and the forest initially underestimated positive grades by roughly 1.56 points on average. The mean signed errors moved close to zero after refitting. Positive grades define a group that can only be identified after the semester. The main forecast retains all students.

## Research questions

1. Do nonlinear models improve held-out MAE over the median and linear baselines?
2. Does admission grade add predictive information beyond the other predefined
   enrollment characteristics?

The response is `Curricular units 1st sem (grade)` from the public Portalegre
dataset. The original `Target` classification label is excluded from modeling.
The study concerns overall recorded semester performance in Portugal.

## Repository layout

<table align="center">
  <thead>
    <tr><th align="center">Location</th><th align="center">Purpose</th></tr>
  </thead>
  <tbody>
    <tr><td align="center"><code>src/</code></td><td align="center">Data auditing, preprocessing, model training, evaluation, and figures</td></tr>
    <tr><td align="center"><code>config/</code></td><td align="center">Experiment settings, fixed data partitions, and model lock</td></tr>
    <tr><td align="center"><code>data/</code></td><td align="center">Original dataset, data documentation, and audit outputs</td></tr>
    <tr><td align="center"><code>notebooks/</code></td><td align="center">Notebook for exploring the data and baseline models</td></tr>
    <tr><td align="center"><code>results/</code></td><td align="center">Results tables and evaluation diagnostics</td></tr>
    <tr><td align="center"><code>tests/</code></td><td align="center">Automated checks</td></tr>
    <tr><td align="center"><code>requirements.txt</code></td><td align="center">Direct Python dependencies</td></tr>
    <tr><td align="center"><code>requirements-lock.txt</code></td><td align="center">Pinned dependency versions for reproduction</td></tr>
    <tr><td align="center"><code>.gitignore</code></td><td align="center">Files and folders excluded from version control</td></tr>
  </tbody>
</table>


## Visualizations

The dark-theme README figures are generated from the existing frozen data partitions and reported result summaries. They are separate from the original report figures and do not change the experiment or retrain any model.

```bash
python -m src.readme_visuals
```

## Reproduce the analysis

Run the following commands from the repository root. Python 3.12 is required for the reference environment. Create and activate a virtual environment, then install the pinned dependencies from requirements-lock.txt. On macOS and Linux, use the commands below.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
python -m src.figures
python -m src.nonlinear
python -m src.model_results
python -m src.ablation
python -m src.ablation_seeds
python -m src.ablation_results
python -m src.sensitivity
python -m src.sensitivity_results
python -m src.freeze_models
python -m src.holdout
python -m src.holdout_results
python -m src.program_influence
python -m unittest discover -s tests -v

```

The model lock and experiment JSON document the pre-test design. The status in that JSON dates from December 22. The holdout command verifies the lock, refits on development students and checks existing predictions on rerun. The results command computes diagnostics from those predictions. Use the locked environment for the reference run. Individual predictions remain local. Reproducing the evaluation does not create a new test set.

To study interactively use `python -m jupyterlab notebooks/01_audit_and_baselines.ipynb`. To reproduce the saved notebook and HTML, run these commands in the same environment.

```bash
python -m nbconvert --execute --to notebook --inplace notebooks/01_audit_and_baselines.ipynb
python -m nbconvert --to html notebooks/01_audit_and_baselines.ipynb
```

The source CSV uses a zero-based row position in the analysis. `config/partitions.csv` stores the immutable mapping. Fold 0 identifies the final test students. Fold numbers 1 through 5 identify the validation fold for each development student. All partitions are stratified by program. The source file does not contain a separate student ID. The unit of analysis follows the dataset's one-row-per-student definition.

## Evaluation commitments

- Freeze an 80/20 student-level split, stratified by degree program, with seed 42.
- Tune using five-fold cross-validation within training data only.
- Fit encoders and scalers inside each training fold; no missing values were imputed.
- Use identical evaluation students and predictor sets when comparing methods.
- Report MAE primarily and RMSE secondarily, in grade points.
- Exclude all first-/second-semester academic fields from predictors.
- Retain zero-valued outcomes in the main analysis. Report a separate,
  clearly qualified positive-outcome sensitivity analysis.
- Use the held-out test set after model choices are frozen.

The experiment settings are documented in config/experiment.json. The fixed data partitions are stored in config/partitions.csv, and the frozen model choices are recorded in config/model_lock.json.

## Data and attribution

Realinho, V., Vieira Martins, M., Machado, J., and Baptista, L. (2021).
*Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository.
[Dataset DOI](https://doi.org/10.24432/C5MC89).
Data are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The CSV is included unchanged; see [data provenance and limitations](data/README.md).

Data descriptor: Realinho et al. (2022),
[*Predicting Student Dropout and Academic Success*](https://doi.org/10.3390/data7110146).

## License and research status

The original software code in this repository is licensed under the [MIT License](LICENSE). The UCI dataset remains under CC BY 4.0, as described above; third-party materials retain their respective licenses.

This is an independent academic course project and a foundation for further research, not a peer-reviewed publication or an official publication of Fudan University. Before practical use, the meaning of recorded zeros should be confirmed with the institution and the models evaluated on a later independent cohort. Predictions should support human judgment rather than determine individual student decisions.
