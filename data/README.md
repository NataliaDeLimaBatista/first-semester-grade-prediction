# Data provenance and interpretation

## Source

Realinho, V., Vieira Martins, M., Machado, J., and Baptista, L. (2021).
*Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository.
[DOI: 10.24432/C5MC89](https://doi.org/10.24432/C5MC89).

License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
Credit the dataset creators when reusing or redistributing these data.

Data descriptor: Realinho, V., Machado, J., Baptista, L., and Martins, M. V. (2022).
*Predicting Student Dropout and Academic Success*. Data, 7(11), 146.
[DOI: 10.3390/data7110146](https://doi.org/10.3390/data7110146).

## Local copy

The dataset CSV is included at raw/uci_student_academic_success.csv.
The file was renamed for clarity. Its contents are preserved unchanged;
the SHA-256 checksum below identifies the raw file used in this project.    

SHA-256:
`3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`

The CSV uses UTF-8 with BOM and a semicolon delimiter. Read it with
`encoding="utf-8-sig"` and `sep=";"`. The header for
`Daytime/evening attendance` contains trailing whitespace; strip column-name
whitespace after loading without editing the preserved raw file.

## Existing descriptive audit

The December 11 audit in `audit/initial_data_audit.json` found:

- 4,424 student rows and 37 columns, including the original `Target` label.
- No empty cells and no exact duplicate rows.
- 718 zero-valued first-semester grade outcomes and 3,706 positive outcomes.
- All zero-valued outcomes coincide with zero approved first-semester units.

These checks have not resolved the administrative meaning of zero. Retain the
recorded values in the primary analysis and document the definition. The
positive-outcome sensitivity describes a selected subgroup.

The response for this project is `Curricular units 1st sem (grade)`. This is a
regression task defined from a published field, not the dataset's original
dropout/enrolled/graduate classification task. Original `Target` labels and
semester academic records are excluded from predictors. The file does not
provide entry year; do not claim a temporal evaluation.

## Reproducing the data preparation

From the Code directory, activate the Python environment and follow the
instructions in ../README.md.

The command `python -m src.figures` runs the data audit and baseline
analysis and generates the associated figures and tables. It also
recreates the derived data required by subsequent analysis modules.

Generated files in processed/ are excluded from version control.
Keep the raw CSV unchanged. The fixed student partitions are stored
in ../config/partitions.csv.
