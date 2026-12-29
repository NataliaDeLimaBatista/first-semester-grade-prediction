"""Paired errors, subgroup diagnostics and LaTeX fragments for the ablation."""
import json
import numpy as np
import pandas as pd

from .ablation import FULL, REDUCED, METHODS, read_predictions, check_design
from .ablation_seeds import EXTRA_SEEDS
from .audit import TABLES, require
from .figures import FIG, TEX, TEAL, INK, plt, save, tex_rows
from .nonlinear import FAMILIES, FOLDS, SETS, development

NAMES = {'OLS': 'OLS', 'SVR': 'SVR', 'RF': 'Random forest'}


def paired_results(out):
    """Use equal fold weights for the main score, equal student weights within groups."""
    f = out.fold
    require(out.index.is_unique and set(f.unique()) == set(FOLDS), 'Development folds only')
    require(np.isfinite(out.to_numpy()).all(), 'Missing paired predictions')
    detail, summary, groups = [], [], []
    for family in METHODS:
        a = (out[family+'_'+FULL]-out.observed).abs()
        b = (out[family+'_'+REDUCED]-out.observed).abs()
        d = b-a
        shift = (out[family+'_'+REDUCED] - out[family+'_'+FULL]).abs()
        scores = pd.DataFrame({
            'mae_with': a.groupby(f).mean(), 'mae_without': b.groupby(f).mean(),
            'rmse_with': np.sqrt(a.pow(2).groupby(f).mean()),
            'rmse_without': np.sqrt(b.pow(2).groupby(f).mean())})
        for metric in ('mae', 'rmse'):
            scores['delta_'+metric] = scores[metric+'_without']-scores[metric+'_with']
        avg = scores.mean()
        summary.append(dict(model=family, n=len(out), **avg.to_dict(),
                            shifted_at_least_one=int(shift.ge(1).sum()),
                            mean_absolute_shift=shift.mean(),
                            folds_favoring_inclusion=int(scores.delta_mae.gt(0).sum()),
                            students_closer_with=int(d.gt(0).sum()),
                            students_closer_without=int(d.lt(0).sum()), ties=int(d.eq(0).sum())))
        scores['n_valid'] = f.value_counts()
        scores.insert(0, 'model', family)
        detail.append(scores.reset_index())
        # Difference of squares gives an exact additive decomposition of RMSE:
        # (MSE_without - MSE_with) / (RMSE_without + RMSE_with), within each fold.
        scale = f.map(scores.rmse_without + scores.rmse_with)
        squared_change = (b.pow(2)-a.pow(2))/scale.where(scale.ne(0), 1.)
        for group, mask in [('zero', out.observed.eq(0)), ('positive', out.observed.gt(0))]:
            # Fill the other group with zero to retain the full fold denominator.
            groups.append(dict(model=family, group=group, n=int(mask.sum()),
                               mae_with=a[mask].mean(), mae_without=b[mask].mean(),
                               delta_mae=d[mask].mean(),
                               mae_contribution=d.where(mask, 0.).groupby(f).mean().mean(),
                               rmse_contribution=squared_change.where(mask, 0.).groupby(f).mean().mean()))
        for metric in ('mae', 'rmse'):
            total = sum(g[metric+'_contribution'] for g in groups[-2:])
            require(np.isclose(total, avg['delta_'+metric]), 'Group contributions do not reconcile')
    return pd.DataFrame(summary), pd.concat(detail, ignore_index=True), pd.DataFrame(groups)


def check_inputs(folds):
    """Verify both sides of every pair against the fold logs from the original fits."""
    ols = pd.read_csv(TABLES/'cv_folds.csv').set_index(['model','fold'])
    for variant, filename, settings, side in [
            (FULL, 'tuning_folds.csv', 'tuning_selected.json', 'with'),
            (REDUCED, 'ablation_search.csv', 'ablation_selected.json', 'without')]:
        search = pd.read_csv(TABLES/filename)
        winners = json.loads((TABLES/settings).read_text())
        for family in METHODS:
            key = family+'_'+variant
            if family == 'OLS':
                expected = ols.loc[key]
            else:
                grid = search[(search.model == family) & (search.feature_set == variant)]
                best = winners[key]
                require(best['candidate'] == grid.groupby('candidate').mae.mean().idxmin(),
                        'Wrong candidate selected')
                expected = grid[grid.selected].set_index('fold')
                require(all(json.loads(x) == best['params'] for x in expected.params),
                        'Mismatch between saved and selected settings')
            actual = folds[folds.model == family].set_index('fold')
            for metric in ('mae', 'rmse'):
                np.testing.assert_allclose(actual[metric+'_'+side], expected.sort_index()[metric],
                                           rtol=1e-11, atol=1e-12)


def seed_plot(folds, seeds):
    """Show algorithmic variability on fixed students, not confidence intervals."""
    rf = folds[folds.model == 'RF'].set_index('fold').delta_mae
    dots = seeds.pivot(index='fold', columns='seed', values='delta_mae')
    require(tuple(dots.columns) == EXTRA_SEEDS and tuple(dots.index) == FOLDS
            and np.isfinite(dots.values).all(), 'Incomplete seed runs')
    fig, ax = plt.subplots(figsize=(9.2, 2.64))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#DFE9EE', lw=.8)
    ax.axvline(0, color=INK, lw=1.1)
    # Tiny deterministic offsets separate forest runs on the same validation fold.
    for j, k in enumerate(FOLDS):
        ax.scatter(dots.loc[k], j+np.linspace(-.20,.20,len(EXTRA_SEEDS)), s=23,
                   color='#91A7B5', alpha=.9, label='Additional seeds (43–52)' if j==0 else None)
    ax.scatter(rf, np.arange(len(FOLDS)), s=65, marker='D', linewidth=.9, edgecolors='white',
               color=TEAL, zorder=4, label='Primary seed (42)')
    ax.set(yticks=np.arange(len(FOLDS)), yticklabels=[f'Fold {i}' for i in FOLDS],
           xlim=(-.065,.065), ylim=(4.56,-.56))
    ax.set_xticks(np.arange(-3,4)*.02, ['−0.06','−0.04','−0.02','0','+0.02','+0.04','+0.06'])
    ax.text(.225,1.05,'Lower MAE without admission grade',transform=ax.transAxes,
            ha='center', weight='bold', fontsize=10.5)
    ax.text(.775,1.05,'Lower MAE with admission grade',transform=ax.transAxes,
            ha='center', weight='bold', fontsize=10.5)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1],labels[::-1],loc='upper center',bbox_to_anchor=(.5,-.12),
              frameon=False,ncol=2,handletextpad=.3)
    save(fig, 'ablation_forest')


def render():
    check_design(SETS[FULL], SETS[REDUCED])
    z, fold = development()
    out = read_predictions('ablation_predictions.csv', z, fold)
    results, folds, groups = paired_results(out)
    check_inputs(folds)
    results.to_csv(TABLES/'ablation_summary.csv', index=False)
    folds.to_csv(TABLES/'ablation_folds.csv', index=False)
    groups.to_csv(TABLES/'ablation_groups.csv', index=False)
    TEX.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True,parents=True)
    seeds = pd.read_csv(TABLES/'ablation_forest_seeds.csv')
    seed_plot(folds, seeds)
    tex_rows('ablation.tex', [[NAMES[r.model], f'{r.mae_with:.4f}', f'{r.mae_without:.4f}',
                              f'${r.delta_mae:+.4f}$', f'${r.delta_rmse:+.4f}$',
                              f'{r.folds_favoring_inclusion}/{len(FOLDS)}'] for r in results.itertuples()])
    rf = groups[groups.model == 'RF'].set_index('group')
    extra = seeds.groupby('seed').delta_mae.mean()
    macros = {f'Abl{r.model}':f'{abs(r.delta_mae):.4f}' for r in results.itertuples()}
    macros.update(ShiftRF=int(results.set_index('model').loc['RF','shifted_at_least_one']),
                  ZeroRMSE=f'{rf.loc["zero","rmse_contribution"]:+.4f}',
                  PosRMSE=f'{rf.loc["positive","rmse_contribution"]:+.4f}',
                  SeedMin=f'{extra.min():.4f}', SeedMax=f'{extra.max():.4f}')
    (TEX/'ablation_numbers.tex').write_text(''.join(
        r'\newcommand{'+chr(92)+k+'}{'+str(v)+'}\n' for k,v in macros.items()))
    return results


if __name__ == '__main__':
    print(render().round(6).to_string(index=False))
