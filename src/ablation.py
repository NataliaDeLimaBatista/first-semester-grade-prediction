"""Admission-grade ablation on development folds only. Positive deltas favor inclusion."""
import json

import numpy as np
import pandas as pd

from .audit import A, ALLOWED, LOCAL, TABLES, Y, require
from .baselines import SETS
from .nonlinear import FAMILIES, FOLDS, development, search

FULL = 'B_extended'
REDUCED = 'B_without_admission'
METHODS = ('OLS', *FAMILIES)


def check_design(full, reduced):
    require(len(full) == len(ALLOWED) and set(full) == ALLOWED,
            'Full design must contain exactly the six enrollment fields')
    require(reduced == [field for field in full if field != A],
            'Remove only Admission grade, preserving the other fields')


def read_predictions(name, z, fold):
    data = pd.read_csv(LOCAL/name, index_col='row_id')
    require(data.index.is_unique and data.fold.equals(fold) and data.observed.equals(z[Y]),
            f'Unmatched observations or folds in {name}')
    return data


def fit_reduced():
    """Use the saved full predictions and the pre-existing OLS ablation."""
    check_design(SETS[FULL], SETS[REDUCED])
    z, fold = development()
    full = read_predictions('development_predictions.csv', z, fold)
    linear = read_predictions('oof_predictions.csv', z, fold)
    require(full.OLS_B_extended.equals(linear.OLS_B_extended), 'Inconsistent OLS inputs')
    out = full[['fold', 'observed', *[m+'_'+FULL for m in METHODS]]].copy()
    out['OLS_'+REDUCED] = linear['OLS_'+REDUCED]
    selected, records = {}, []
    # Withhold the excluded column even from the input to the tuning function.
    reduced = z[SETS[REDUCED]+[Y]]
    for family in FAMILIES:
        name = family+'_'+REDUCED
        best, prediction, rows = search(reduced, fold, family, REDUCED)
        out[name] = prediction
        selected[name] = best
        records.extend(dict(r, selected=r['candidate'] == best['candidate']) for r in rows)
        print(name, best, flush=True)
    require(np.isfinite(out.to_numpy()).all(), 'Incomplete forecasts')
    out.to_csv(LOCAL/'ablation_predictions.csv')
    pd.DataFrame(records).to_csv(TABLES/'ablation_search.csv', index=False)
    (TABLES/'ablation_selected.json').write_text(json.dumps(selected, indent=2)+'\n')


if __name__ == '__main__':
    fit_reduced()
