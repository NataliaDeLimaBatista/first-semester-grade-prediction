"""Exploratory accounting of the fixed SVR advantage using program summaries only."""
import numpy as np
import pandas as pd

from .audit import TABLES, require

SVR = 'SVR_B_extended'
REFERENCES = ('Median', 'OLS_B_extended')


def program_influence(group_scores):
    """Reweight existing absolute errors. No refitting, model selection or new test."""
    rows = group_scores.loc[
        group_scores.cohort.eq('primary') & group_scores.group.eq('program')
        & group_scores.model.isin([*REFERENCES, SVR])
    ].copy()
    rows['program'] = pd.to_numeric(rows.level, errors='raise')
    counts = rows.pivot(index='program', columns='model', values='n')
    errors = rows.pivot(index='program', columns='model', values='mae')
    require(set(errors.columns) == {*REFERENCES, SVR} and len(counts) == 17
            and counts.notna().all().all() and counts.nunique(axis=1).eq(1).all()
            and counts.gt(0).all().all() and counts[SVR].sum() == 885,
            'Expected matched scores for 885 students and 17 programs')
    require(np.isfinite(errors).all().all() and errors.ge(0).all().all(),
            'Invalid program MAE')
    n = counts[SVR]
    total = n.sum()
    results = []
    for ref in REFERENCES:
        absolute_gain = n * (errors[ref] - errors[SVR])
        net = absolute_gain.sum()
        for code, gain in absolute_gain.items():
            kept = total - n.at[code]
            results.append(dict(
                reference=ref, comparison=SVR, program=code, n_program=n.at[code],
                n_remaining=kept, full_gain=net/total,
                contribution=gain/total, share_of_net_gain=gain/net if net else np.nan,
                remaining_gain=(net-gain)/kept))
    return pd.DataFrame(results)


if __name__ == '__main__':
    results = program_influence(pd.read_csv(TABLES/'test_groups.csv'))
    results.to_csv(TABLES/'program_influence.csv', index=False)
    print(results.loc[results.program.eq(171)].round(4).to_string(index=False))
    print(results.groupby('reference').remaining_gain.agg(['min','max']))
