"""Select nonlinear regressors on frozen development folds, without test grades."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from .audit import ALLOWED, CFG, LOCAL, ROOT, TABLES, Y, require
from .baselines import SETS, make_features, scores

FAMILIES = ('SVR', 'RF')
INPUTS = ('A_core', 'B_extended')
FOLDS = tuple(range(1, CFG['cross_validation']['n_splits'] + 1))


def development():
    """Load only development outcomes. Split membership is checked before any fit."""
    z = pd.read_csv(LOCAL / 'development.csv', index_col='row_id')
    ids = pd.read_csv(ROOT / 'config/partitions.csv', index_col='row_id').validation_fold
    require(ids.index.is_unique and set(ids.unique()) == {0, *FOLDS}, 'Invalid partition file')
    fold = ids.loc[ids.gt(0)]
    require(z.index.equals(fold.index), 'Development membership differs from frozen split')
    require(set(z) == ALLOWED | {Y} and np.isfinite(z.to_numpy()).all(), 'Check development fields')
    return z, fold


def parameters(family):
    """Split fixed options and grid axes as specified in the proposal."""
    require(family in FAMILIES, 'Unknown model')
    opts = CFG['models']['svr_rbf' if family == 'SVR' else 'random_forest']
    return list(ParameterGrid({k: v if isinstance(v, list) else [v] for k, v in opts.items()}))


def estimator(family, fields, params):
    require(family in FAMILIES, 'Unknown model')
    if family == 'SVR':
        prep, model = make_features(fields, 'svr'), SVR(kernel='rbf', **params)
    else:
        prep = make_features(fields, 'forest')
        model = RandomForestRegressor(bootstrap=True, criterion='squared_error', n_jobs=1, **params)
    return Pipeline([('prepare', prep), ('model', model)])


def evaluate(z, fold, family, fields, params):
    """A fresh preprocessing pipeline learns on four folds for each prediction."""
    require(z.index.is_unique and z.index.equals(fold.index), 'Misaligned fold labels')
    require(set(fold.unique()) == set(FOLDS), 'Development folds only')
    pred = pd.Series(np.nan, index=z.index)
    stats = []
    X = z[fields]
    for k in FOLDS:
        val = fold.eq(k)
        fitted = estimator(family, fields, params).fit(X.loc[~val], z.loc[~val, Y])
        pred.loc[val] = fitted.predict(X.loc[val])
        stats.append(dict(fold=k, n_fit=int((~val).sum()), n_valid=int(val.sum()),
                          **scores(z.loc[val, Y], pred.loc[val])))
    require(np.isfinite(pred).all(), 'Incomplete fold predictions')
    return pred, stats


def search(z, fold, family, feature_set, workers=4):
    """Select by unweighted mean of fold MAEs. Grid order breaks exact ties."""
    grid = parameters(family)
    fields = SETS[feature_set]

    def fit(params):
        return evaluate(z, fold, family, fields, params)

    rows, best = [], None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (pred, stats) in enumerate(pool.map(fit, grid), start=1):
            key = dict(model=family, feature_set=feature_set, candidate=i,
                       params=json.dumps(grid[i-1], sort_keys=True))
            rows.extend({**key, **s} for s in stats)
            mean = float(np.mean([s['mae'] for s in stats]))
            if best is None or mean < best['mean_mae']:
                best = dict(candidate=i, params=grid[i-1], mean_mae=mean)
                selected = pred
    return best, selected, rows


def summarize(out):
    """Compute fold means for selection and pooled subgroup errors for diagnosis."""
    rows = []
    for model in out.columns.drop(['fold', 'observed']):
        error = out[model] - out.observed
        mae = error.abs().groupby(out.fold).mean()
        rmse = np.sqrt(error.pow(2).groupby(out.fold).mean())
        zeros = out.observed.eq(0)
        rows.append(dict(model=model, n=len(out), mean_mae=mae.mean(), sd_mae=mae.std(),
                         mean_rmse=rmse.mean(), sd_rmse=rmse.std(), pooled_mae=error.abs().mean(),
                         zero_mae=error[zeros].abs().mean(), positive_mae=error[~zeros].abs().mean(),
                         below_scale=int(out[model].lt(0).sum()), above_scale=int(out[model].gt(20).sum())))
    return pd.DataFrame(rows)


def run():
    z, fold = development()
    baseline = pd.read_csv(LOCAL / 'oof_predictions.csv', index_col='row_id')
    require(baseline.fold.equals(fold) and baseline.observed.equals(z[Y]), 'Regenerate aligned baselines')
    out = baseline[['fold', 'observed', 'Median', *['OLS_'+s for s in INPUTS]]].copy()
    winners, rows = {}, []
    for feature_set in INPUTS:
        for family in FAMILIES:
            label = family + '_' + feature_set
            print('Tuning', label, flush=True)
            best, out[label], trials = search(z, fold, family, feature_set)
            winners[label] = best
            rows.extend(trials)
            print(best, flush=True)
    summary = summarize(out)
    for label, best in winners.items():
        require(np.isclose(summary.set_index('model').loc[label, 'mean_mae'], best['mean_mae']),
                'Selected predictions do not reproduce the score')
    results = pd.DataFrame(rows)
    results['selected'] = [r.candidate == winners[r.model+'_'+r.feature_set]['candidate']
                           for r in results.itertuples()]
    results.to_csv(TABLES / 'tuning_folds.csv', index=False)
    summary.to_csv(TABLES / 'development_models.csv', index=False)
    (TABLES / 'tuning_selected.json').write_text(json.dumps(winners, indent=2)+'\n')
    out.to_csv(LOCAL / 'development_predictions.csv')
    return summary


if __name__ == '__main__':
    print(run().round(5).to_string(index=False))
