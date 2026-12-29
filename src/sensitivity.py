"""Positive-grade sensitivity analysis on the original development folds."""
import json

import numpy as np
import pandas as pd

from .ablation import FULL, REDUCED, check_design, read_predictions
from .audit import LOCAL, TABLES, Y, require
from .baselines import SETS, cross_validate
from .nonlinear import FAMILIES, FOLDS, development, search

LABELS = ['Median'] + [m + '_' + s for s in SETS for m in ('OLS', *FAMILIES)]


def eligible(z, fold):
    """Subset the development sample only after checking the original assignment."""
    require(z.index.is_unique and z.index.equals(fold.index), 'Misaligned development rows')
    require(set(fold) == set(FOLDS), 'Development folds only')
    require(z[Y].between(0, 20).all(), 'Invalid outcome')
    keep = z[Y].gt(0)
    require(set(fold[keep]) == set(FOLDS), 'Empty positive validation fold')
    return z.loc[keep], fold.loc[keep]


def primary_predictions(z, fold):
    primary = read_predictions('development_predictions.csv', z, fold)
    ablation = read_predictions('ablation_predictions.csv', z, fold)
    for family in ('OLS', *FAMILIES):
        base = family + '_' + FULL
        require(primary[base].equals(ablation[base]), 'Different set B predictions')
        name = family + '_' + REDUCED
        primary[name] = ablation[name]
    return primary[['fold', 'observed', *LABELS]]


def paired_scores(primary, refit):
    """Use identical positive validation rows for both training regimes."""
    same = primary.loc[primary.observed.gt(0)]
    require(same.index.is_unique and same[['fold', 'observed']].equals(refit[['fold', 'observed']]),
            'Unmatched positive students, outcomes or fold labels')
    require(set(refit.fold) == set(FOLDS), 'Expected five positive validation folds')
    rows = []
    for model in LABELS:
        before = same[model] - same.observed
        after = refit[model] - refit.observed
        require(np.isfinite(before).all() and np.isfinite(after).all(), 'Missing prediction')
        for k in FOLDS:
            val = refit.fold.eq(k)
            old, new = before[val], after[val]
            rows.append(dict(model=model, fold=k, n_fit_all=int(primary.fold.ne(k).sum()),
                             n_fit_positive=int((~val).sum()), n_valid=int(val.sum()),
                             all_fit_mae=old.abs().mean(), positive_fit_mae=new.abs().mean(),
                             mae_reduction=old.abs().mean()-new.abs().mean(),
                             all_fit_rmse=np.sqrt(old.pow(2).mean()),
                             positive_fit_rmse=np.sqrt(new.pow(2).mean()),
                             all_fit_bias=old.mean(), positive_fit_bias=new.mean()))
    by_fold = pd.DataFrame(rows)
    grouped = by_fold.groupby('model', sort=False)
    metrics = ['all_fit_mae', 'positive_fit_mae', 'mae_reduction', 'all_fit_rmse',
               'positive_fit_rmse', 'all_fit_bias', 'positive_fit_bias']
    summary = grouped[metrics].mean()
    summary.insert(0, 'n', grouped.n_valid.sum())
    summary['folds_lower_mae'] = grouped.mae_reduction.apply(lambda s: int((s > 0).sum()))
    return by_fold, summary.reset_index()


def run():
    check_design(SETS[FULL], SETS[REDUCED])
    z, fold = development()
    primary = primary_predictions(z, fold)
    positive, restricted = eligible(z, fold)
    out, _, _ = cross_validate(positive, restricted)
    print('Positive validation counts:', restricted.value_counts().sort_index().tolist(), flush=True)
    selected, trace = {}, []
    for feature_set, fields in SETS.items():
        for family in FAMILIES:
            name = family + '_' + feature_set
            best, out[name], trials = search(positive[fields+[Y]], restricted, family, feature_set)
            selected[name] = best
            trace.extend(dict(t, selected=t['candidate'] == best['candidate']) for t in trials)
            print(name, best, flush=True)
    folds, summary = paired_scores(primary, out)
    for model, item in selected.items():
        mae = summary.set_index('model').at[model, 'positive_fit_mae']
        require(np.isclose(mae, item['mean_mae']), 'Selected score mismatch')
    out[['fold', 'observed', *LABELS]].to_csv(LOCAL/'sensitivity_predictions.csv')
    pd.DataFrame(trace).to_csv(TABLES/'sensitivity_search.csv', index=False)
    (TABLES/'sensitivity_selected.json').write_text(json.dumps(selected, indent=2)+'\n')
    folds.to_csv(TABLES/'sensitivity_folds.csv', index=False)
    summary.to_csv(TABLES/'sensitivity_summary.csv', index=False)
    return summary


if __name__ == '__main__':
    print(run().round(5).to_string(index=False))
