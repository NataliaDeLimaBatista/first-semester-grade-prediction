"""Score the locked December 22 protocols. No test-driven model changes."""
import warnings

import numpy as np
import pandas as pd

from .ablation import FULL, REDUCED, METHODS
from .audit import CFG, C, LOCAL, RAW, TABLES, Y, require
from .baselines import SETS, design
from .freeze_models import PARTITIONS, refit
from .sensitivity import LABELS

N_BOOT = 10_000
SEED = 42
CORE = ['Median'] + [m+'_'+FULL for m in METHODS]


def load_test():
    ids = pd.read_csv(PARTITIONS, index_col='row_id').validation_fold
    mask = ids.eq(0)
    require(mask.sum() == 885 and ids.index.is_unique, 'Unexpected final test membership')
    test = pd.read_csv(RAW, sep=CFG['delimiter'], usecols=SETS[FULL]+[Y],
                       skiprows=(ids.index[~mask]+1).tolist())
    test.index = ids.index[mask]
    return test


def predict(models, features):
    require(set(features) == set(SETS[FULL]) and features.index.is_unique, 'Enrollment fields only')
    require(list(models) == LABELS, 'Expected the complete model lock')
    out = pd.DataFrame(index=features.index)
    for name, fit in models.items():
        fields = [] if name == 'Median' else SETS[name.split('_',1)[1]]
        with warnings.catch_warnings():
            # Same all-zero fallback as validation for unseen categories.
            warnings.filterwarnings('ignore', message='Found unknown categories.*', category=UserWarning)
            out[name] = fit.predict(design(features, fields))
    require(np.isfinite(out.to_numpy()).all(), 'Missing test prediction')
    return out


def forecasts():
    models = refit()  # verifies the archived settings and fits only development rows
    test = load_test()
    for cohort, fitted in models.items():
        eligible = test if cohort == 'primary' else test.loc[test[Y].gt(0)]
        pred = predict(fitted, eligible[SETS[FULL]])
        table = pd.concat([eligible[[C,Y]].rename(columns={Y:'observed',C:'program'}), pred], axis=1)
        path = LOCAL/f'test_{cohort}.csv'
        if path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(path, index_col='row_id'), table,
                                          atol=1e-10, rtol=1e-10)
        else:
            table.to_csv(path)


def describe(part, name):
    err = part[name]-part.observed
    a = err.abs()
    return dict(model=name, n=len(part), mae=a.mean(), rmse=np.sqrt(err.pow(2).mean()),
                bias=err.mean(), median_ae=a.median(), p90_ae=a.quantile(.90),
                within_one=int(a.le(1).sum()), over_ten=int(a.gt(10).sum()),
                over_ten_zero=int((a.gt(10)&part.observed.eq(0)).sum()),
                below_zero=int(part[name].lt(0).sum()), above_twenty=int(part[name].gt(20).sum()),
                min_prediction=part[name].min(), max_prediction=part[name].max())


def contrasts():
    for baseline in ('Median', 'OLS_'+FULL):
        for m in ('SVR','RF'):
            yield 'baseline', baseline, m+'_'+FULL
    for m in METHODS:
        yield 'admission', m+'_'+REDUCED, m+'_'+FULL


def paired_bootstrap(differences, programs, draws=N_BOOT):
    """One resampled set of student indices for all model pairs within a draw."""
    require(differences.index.equals(programs.index) and programs.notna().all()
            and programs.index.is_unique, 'Unpaired rows')
    rng = np.random.default_rng(SEED)
    values = differences.to_numpy()
    totals = np.zeros((draws, values.shape[1]))
    for _, idx in programs.groupby(programs, sort=True).indices.items():
        # Fixed stratum size. Process in batches to bound temporary allocations.
        for start in range(0, draws, 250):
            stop = min(start+250, draws)
            sample = rng.choice(idx, (stop-start, len(idx)), replace=True)
            totals[start:stop] += values[sample].sum(axis=1)
    return np.quantile(totals/len(programs), [.025,.975], axis=0)


def paired(out, cohort):
    errors = out[LABELS].sub(out.observed,axis=0).abs()
    pairs = list(contrasts())
    delta = pd.concat([errors[a]-errors[b] for _,a,b in pairs], axis=1)
    lo,hi = paired_bootstrap(delta,out.program)
    for i,(question,a,b) in enumerate(pairs):
        d = delta.iloc[:,i]
        yield dict(cohort=cohort, question=question, reference=a, comparison=b, n=len(d),
                   delta_mae=d.mean(), lower95=lo[i], upper95=hi[i],
                   closer_comparison=int(d.gt(0).sum()), closer_reference=int(d.lt(0).sum()),
                   ties=int(d.eq(0).sum()))


def analyze():
    test = load_test()
    summary, groups, comparisons = [], [], []
    data = {}
    for cohort in ('primary','sensitivity'):
        out = pd.read_csv(LOCAL/f'test_{cohort}.csv',index_col='row_id')
        expected = test if cohort=='primary' else test[test[Y].gt(0)]
        require(out.index.equals(expected.index) and out.observed.equals(expected[Y])
                and out.program.equals(expected[C]) and np.isfinite(out[LABELS].to_numpy()).all(),
                'Unmatched test sample')
        data[cohort] = out
        summary.extend(dict(cohort=cohort, **describe(out,m)) for m in LABELS)
        comparisons.extend(paired(out,cohort))
        for grouping, labels in [('program',out.program),
                                  ('outcome',np.where(out.observed.gt(0),'positive','zero'))]:
            for value, part in out.groupby(labels):
                for name in CORE:
                    d = describe(part,name)
                    e = out[name]-out.observed
                    groups.append(dict(cohort=cohort, group=grouping, level=value,
                                       n_zero=int(part.observed.eq(0).sum()), **d,
                                       abs_share=d['mae']*len(part)/e.abs().sum(),
                                       sq_share=d['rmse']**2*len(part)/e.pow(2).sum()))
    main, pos = data.values()
    summary.extend(dict(cohort='primary_on_positive', **describe(main.loc[pos.index],m)) for m in LABELS)
    for filename, rows in [('test_scores',summary), ('test_groups',groups), ('test_paired',comparisons)]:
        pd.DataFrame(rows).to_csv(TABLES/(filename+'.csv'),index=False)
    print(pd.DataFrame(summary).loc[:,['cohort','model','n','mae','rmse','bias','over_ten','over_ten_zero',
                                        'below_zero','above_twenty']].round(4).to_string(index=False))


if __name__ == '__main__':
    forecasts()
    analyze()
