"""Post hoc forest diagnostic. Vary only bootstrap/tree randomness, never the folds.

The primary run uses seed 42. After observing the small negative forest contrast,
we specified ten consecutive additional seeds, 43 through 52. These reruns
are descriptive and do not participate in selection or replace the main fit.
"""
from concurrent.futures import ThreadPoolExecutor
import json

import pandas as pd

from .ablation import FULL, REDUCED, check_design
from .audit import TABLES, require
from .nonlinear import FOLDS, SETS, development, evaluate

EXTRA_SEEDS = tuple(range(43, 53))


def run():
    z, fold = development()
    check_design(SETS[FULL], SETS[REDUCED])
    primary = json.loads((TABLES/'tuning_selected.json').read_text())['RF_'+FULL]['params']
    reduced = json.loads((TABLES/'ablation_selected.json').read_text())['RF_'+REDUCED]['params']
    require(primary == reduced and primary['random_state'] == 42,
            'Diagnostic assumes identical selected forest settings and primary seed 42.')

    def pair(seed):
        params = dict(primary, random_state=seed)
        _, a = evaluate(z, fold, 'RF', SETS[FULL], params)
        _, b = evaluate(z, fold, 'RF', SETS[REDUCED], params)
        return [dict(seed=seed, fold=k, mae_with=u['mae'], mae_without=v['mae'],
                     delta_mae=v['mae']-u['mae']) for k, u, v in zip(FOLDS, a, b, strict=True)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for block in pool.map(pair, EXTRA_SEEDS) for row in block]
    data = pd.DataFrame(rows)
    data.to_csv(TABLES/'ablation_forest_seeds.csv', index=False)
    print(data.groupby('seed').delta_mae.mean())


if __name__ == '__main__':
    run()
