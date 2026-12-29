# Development notebook

This notebook covers data validation, attribute types, exploratory
summaries, outlier flags, baseline models, cross-validation, error
metrics, group errors, and influence diagnostics.

Follow the environment setup instructions in ../README.md.
From the Code directory, open the notebook with:

```bash
python -m jupyterlab notebooks/01_audit_and_baselines.ipynb
```

Select the configured Python environment. Use Run All to execute
the notebook.

To export an HTML copy of the saved notebook, run from Code:

```bash
python -m nbconvert --to html notebooks/01_audit_and_baselines.ipynb
```

Nonlinear models, ablation, sensitivity analysis, and final test
evaluation are implemented in the src modules. See ../README.md
for the complete execution sequence and ../results/README.md
for descriptions of the output tables.