"""Held-out errors and diagnostics. All comparisons reuse the locked predictions."""
import numpy as np
import pandas as pd

from .audit import C, LOCAL, TABLES, Y, require
from .figures import FIG, INK, ORANGE, TEAL, TEX, axis, plt, save, tex_rows
from .holdout import CORE, N_BOOT, SEED, analyze, load_test
from .nonlinear import development

NAMES = dict(zip(CORE, ['Median', 'OLS B', 'SVR B', 'Random forest B']))


def diagnostics(d):
    """Account for differences between MAE, RMSE and errors by outcome."""
    rows = []
    for r in CORE:
        for m in CORE:
            if m == r:
                continue
            ref = (d[r]-d.observed).abs()
            model = (d[m]-d.observed).abs()
            denom = np.sqrt(ref.pow(2).mean()) + np.sqrt(model.pow(2).mean())
            for label, mask in [('zero', d.observed.eq(0)), ('positive', d.observed.gt(0))]:
                rows.append(dict(reference=r, comparison=m, group=label, n=int(mask.sum()),
                                 mae_gain=(ref-model)[mask].sum()/len(d),
                                 rmse_gain=(ref.pow(2)-model.pow(2))[mask].sum()/(len(d)*denom)))
    return pd.DataFrame(rows)


def by_program(d):
    """Post-test description of the distribution of unusually large misses."""
    z, _ = development()
    records = []
    for code, sub in d.groupby('program'):
        train = z[z[C].eq(code)]
        for grp, s in sub.groupby(np.where(sub.observed.eq(0),'zero','positive')):
            for label in CORE:
                e = s[label]-s.observed
                records.append(dict(program=code, n_development=len(train),
                    zeros_development=int(train[Y].eq(0).sum()), n_test=len(sub),
                    grade=grp, n=len(s), model=label, mean_observed=s.observed.mean(),
                    mean_prediction=s[label].mean(), mae=e.abs().mean(), bias=e.mean(),
                    over_ten=int(e.abs().gt(10).sum()), below_zero=int(s[label].lt(0).sum())))
    return pd.DataFrame(records)


def plot(d):
    fig, axes = plt.subplots(1,2,figsize=(10,3.35))
    fig.subplots_adjust(wspace=.30)
    for i, ax in enumerate(axes):
        axis(ax, ['A   Observed vs. predicted', 'B   Residuals vs. predicted'][i])
        for mask,col,desc in [(d.observed.gt(0),TEAL,'Positive grade'),
                              (d.observed.eq(0),ORANGE,'Recorded zero')]:
            sub = d[mask]
            x = sub.SVR_B_extended
            y = sub.observed if i == 0 else sub.observed-x
            ax.scatter(x, y, color=col, alpha=.55, s=14, edgecolors='none', label=desc,
                       clip_on=True, zorder=3)
        ax.set_xlim(-1,16)
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.set_xlabel('Predicted grade')
        if i==0:
            ax.plot([0,16],[0,16],color=INK,lw=1,ls='--')
            ax.set(ylim=(-1.1,20), ylabel='Recorded grade')
        else:
            ax.axhline(0,color=INK,lw=1,ls='--')
            ax.set(ylim=(-16.5,16.5),ylabel='Recorded minus predicted')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',
               bbox_to_anchor=(.5,-.22),frameon=False,ncol=2)
    save(fig,'test_svr')


def render():
    analyze()
    d = pd.read_csv(LOCAL/'test_primary.csv',index_col='row_id')
    require(d.index.equals(load_test().index), 'Wrong partition')
    gains = diagnostics(d)
    gains.to_csv(TABLES/'test_contributions.csv',index=False)
    prog = by_program(d)
    prog.to_csv(TABLES/'test_program_outcomes.csv',index=False)
    scores = pd.read_csv(TABLES/'test_scores.csv').set_index(['cohort','model'])
    main = scores.loc['primary']
    contrasts = pd.read_csv(TABLES/'test_paired.csv').query("cohort=='primary'")
    group = pd.read_csv(TABLES/'test_groups.csv').query(
        "cohort=='primary' and group=='outcome'").set_index(['level','model'])
    TEX.mkdir(parents=True,exist_ok=True)
    FIG.mkdir(parents=True,exist_ok=True)
    tex_rows('test_main.tex', [[NAMES[m], f'{main.at[m,"mae"]:.3f}',f'{main.at[m,"rmse"]:.3f}',
             f'{group.at[("zero",m),"mae"]:.3f}',f'{group.at[("positive",m),"mae"]:.3f}',
             str(main.at[m,"within_one"]),str(main.at[m,"over_ten"])] for m in CORE])
    tex_rows('test_paired.tex', [
        [NAMES[r.reference] if r.question=='baseline' else NAMES[r.comparison]+' without admission',
         NAMES[r.comparison],f'${r.delta_mae:+.4f}$',f'$[{r.lower95:+.4f}, {r.upper95:+.4f}]$']
        for r in contrasts.itertuples()])
    tex_rows('test_sensitivity.tex', [
        [NAMES[m],f'{scores.at[("primary_on_positive",m),"mae"]:.3f}',
         f'{scores.at[("sensitivity",m),"mae"]:.3f}',
         f'{scores.at[("sensitivity",m),"rmse"]:.3f}'] for m in CORE])
    plot(d)
    print(f'{len(d)} test rows, {d.program.nunique()} programs, {N_BOOT} paired draws with seed {SEED}.')


if __name__ == '__main__':
    render()
