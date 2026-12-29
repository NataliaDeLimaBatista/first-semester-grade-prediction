"""Record model choices before testing. A rerun verifies the existing lock."""
import hashlib
import json
import sklearn
import numpy as np
import pandas as pd

from .ablation import FULL, REDUCED, check_design
from .audit import CFG, RAW, ROOT, TABLES, Y, require
from .baselines import SETS, design, pipeline
from .nonlinear import FAMILIES, FOLDS, development, estimator, parameters
from .sensitivity import LABELS, eligible

LOCK = ROOT / 'config/model_lock.json'
PARTITIONS = ROOT / 'config/partitions.csv'


def verify_search(log_name, choices_name, sets, fold):
    """Verify complete settings, membership counts and selection against fit logs."""
    trace = pd.read_csv(TABLES/log_name)
    chosen = json.loads((TABLES/choices_name).read_text())
    expected = {m+'_'+s for s in sets for m in FAMILIES}
    require(set(chosen) == expected and set(trace.model+'_'+trace.feature_set) == expected,
            'Unexpected model in search')
    require(trace.n_valid.eq(trace.fold.map(fold.value_counts())).all() and
            (trace.n_valid+trace.n_fit).eq(len(fold)).all(), 'Invalid fold sizes')
    require(np.isfinite(trace[['mae', 'rmse']]).all().all(), 'Invalid search scores')
    for (family, spec), block in trace.groupby(['model', 'feature_set']):
        label = family + '_' + spec
        grid = parameters(family)
        require(set(block.candidate) == set(range(1, len(grid)+1)), 'Incomplete grid')
        for candidate, group in block.groupby('candidate'):
            require(sorted(group.fold) == list(FOLDS) and
                    all(json.loads(p) == grid[candidate-1] for p in group.params),
                    'Incorrect parameters or fold assignments')
        scores = block.groupby('candidate').mae.mean()
        best = scores.idxmin()
        require(best == chosen[label]['candidate'] and grid[best-1] == chosen[label]['params']
                and block.selected.equals(block.candidate.eq(best))
                and abs(chosen[label]['mean_mae'] - scores[best]) < 1e-10,
                'Model choice differs from minimum mean validation MAE')
    return {key: row['params'] for key, row in chosen.items()}


def manifest():
    check_design(SETS[FULL], SETS[REDUCED])
    z, fold = development()
    _, positive = eligible(z, fold)
    ids = pd.read_csv(PARTITIONS, index_col='row_id').validation_fold
    require(len(fold) == 3539 and len(positive) == 2945 and ids.eq(0).sum() == 885,
            'Unexpected split sizes')
    raw_hash = hashlib.sha256(RAW.read_bytes()).hexdigest()
    require(raw_hash == json.loads((ROOT/'data/audit/initial_data_audit.json').read_text())['sha256_csv'],
            'Source file mismatch')
    # A stale derived file can have correct row IDs but different values.
    raw_dev = pd.read_csv(RAW, sep=CFG['delimiter'], usecols=list(z.columns),
                          skiprows=(ids.index[ids.eq(0)]+1).tolist())
    raw_dev.index = fold.index
    pd.testing.assert_frame_equal(z, raw_dev[z.columns], check_exact=True)
    main = verify_search('tuning_folds.csv', 'tuning_selected.json', ['A_core', FULL], fold)
    main.update(verify_search('ablation_search.csv', 'ablation_selected.json', [REDUCED], fold))
    subset = verify_search('sensitivity_search.csv', 'sensitivity_selected.json', SETS, positive)
    return {
        'locked_on': '2026-12-22', 'sklearn': sklearn.__version__,
        'source_sha256': raw_hash,
        'partitions_sha256': hashlib.sha256(PARTITIONS.read_bytes()).hexdigest(),
        'experiment_sha256': hashlib.sha256((ROOT/'config/experiment.json').read_bytes()).hexdigest(),
        'target': Y, 'features': SETS, 'primary_feature_set': FULL,
        'models': LABELS, 'median': CFG['models']['median_baseline'], 'ols': 'LinearRegression',
        'preprocessing': 'Fit inside training. Standardize numeric fields except for RF. '
                         'One-hot encode categories, dropping first only for OLS. Ignore unknowns.',
        'selection': 'Lowest unweighted mean of five fold MAEs, first candidate on exact ties.',
        'primary': {'eligibility': 'all', 'n_fit': len(fold), 'parameters': main},
        'sensitivity': {'eligibility': 'observed grade > 0 in each partition independently',
                        'n_fit': len(positive), 'parameters': subset},
        'evaluation': {
            'held_out_fold': 0, 'n_reserved': int(ids.eq(0).sum()), 'clip_predictions': False,
            'metrics': CFG['metrics'], 'baseline_delta': 'baseline MAE minus model MAE on set B',
            'ablation_delta': 'reduced MAE minus set B MAE',
            'intervals': 'Paired student bootstrap within program, 10000 draws, seed 42, '
                         'central 95% percentile intervals for MAE differences, fitted models fixed.',
            'diagnostics': 'By program and recorded grade group. No further tuning.'
        }
    }


def verify_lock(expected, path=LOCK):
    require(json.loads(path.read_text()) == expected,
            'Changed inputs or model choices. Preserve the existing model lock and review changes.')


def refit():
    """Return both sets of final development fits. No holdout rows are read for fitting."""
    spec = manifest()
    verify_lock(spec)
    z, fold = development()
    restricted, _ = eligible(z, fold)
    models = {}
    for cohort, data in [('primary', z), ('sensitivity', restricted)]:
        fits = {}
        for label in spec['models']:
            if label == 'Median':
                fields, model = [], pipeline([])
            else:
                method, name = label.split('_', 1)
                fields = spec['features'][name]
                model = (pipeline(fields) if method == 'OLS' else
                         estimator(method, fields, spec[cohort]['parameters'][label]))
            fits[label] = model.fit(design(data, fields), data[Y])
        models[cohort] = fits
    return models


if __name__ == '__main__':
    if not LOCK.exists():
        settings = manifest()
        with LOCK.open('x') as stream:
            stream.write(json.dumps(settings, indent=2)+'\n')
    for group, fits in refit().items():
        print(f'{group}: {len(fits)} specifications refitted in memory. No test predictions.')
