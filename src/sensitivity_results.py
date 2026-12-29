"""Explain the positive-outcome comparison using matched validation rows."""
import json
import numpy as np
import pandas as pd

from .ablation import FULL, REDUCED, METHODS, read_predictions
from .audit import TABLES, require
from .figures import FIG, TEX, INK, TEAL, ORANGE, plt, save, tex_rows
from .nonlinear import FOLDS, development
from .sensitivity import LABELS, eligible, paired_scores, primary_predictions

DISPLAY = {'Median': 'Training median', 'OLS_'+FULL: 'OLS B',
           'SVR_'+FULL: 'SVR B', 'RF_'+FULL: 'Random forest B'}


def separate_changes(folds, trace, original):
    """Decompose the change along a fixed path, first refitting, then retuning."""
    rows = []
    for label in LABELS:
        d = folds[folds.model.eq(label)].set_index('fold').sort_index()
        if label in original:
            method, spec = label.split('_', 1)
            setting = original[label]['params']
            sub = trace[trace.model.eq(method) & trace.feature_set.eq(spec)]
            fixed = sub[sub.params.map(lambda p: json.loads(p) == setting)]
            require(sorted(fixed.fold) == list(FOLDS), 'Missing fixed-setting comparison')
            fixed_mae = fixed.set_index('fold').sort_index().mae
            best = sub[sub.selected].set_index('fold').sort_index()
            np.testing.assert_allclose(best.mae, d.positive_fit_mae, atol=1e-10)
            np.testing.assert_allclose(best.rmse, d.positive_fit_rmse, atol=1e-10)
        else:
            require(label == 'Median' or label.startswith('OLS_'), 'Unknown original model')
            fixed_mae = d.positive_fit_mae
        rows.append(dict(model=label, n=int(d.n_valid.sum()), all_fit_mae=d.all_fit_mae.mean(),
                         fixed_positive_mae=fixed_mae.mean(), retuned_positive_mae=d.positive_fit_mae.mean(),
                         refit_gain=(d.all_fit_mae-fixed_mae).mean(),
                         retuning_gain=(fixed_mae-d.positive_fit_mae).mean()))
    return pd.DataFrame(rows)


def bias_plot(s):
    fig, ax = plt.subplots(figsize=(8.6, 2.55))
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#E0E8EB', lw=.7)
    ax.axvline(0, color=INK, lw=1)
    for j, label in enumerate(DISPLAY):
        a, b = s.loc[label, ['all_fit_bias','positive_fit_bias']]
        ax.plot([a,b], [j,j], color='#ACBEC6', lw=2.6, zorder=1)
        for value, color, marker, offset, align, desc in [
                (a, ORANGE, 'o', -.045, 'right', 'Trained on all grades'),
                (b, TEAL, 'D', .045, 'left', 'Trained on positive grades')]:
            ax.scatter(value, j, s=60, color=color, marker=marker, zorder=3,
                       label=desc if j == 0 else None)
            ax.text(value+offset, j, f'{value:+.3f}'.replace('-', '−'), va='center',
                    ha=align, color=color, fontsize=10.3, weight='bold',
                    bbox={'facecolor':'white','linewidth':0,'pad':.5})
    ax.set(xticks=[-1.5, -1, -.5, 0], yticks=range(4), yticklabels=list(DISPLAY.values()),
           xlim=(-1.87,.29), ylim=(3.48,-.48),
           xlabel='Mean signed error on positive grades (prediction minus recorded grade)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5,1.006), ncol=2, frameon=False)
    save(fig, 'sensitivity_bias')


def render():
    z, fold = development()
    pos, restricted = eligible(z, fold)
    refit = read_predictions('sensitivity_predictions.csv', pos, restricted)
    folds, results = paired_scores(primary_predictions(z, fold), refit)
    for frame, name in [(folds, 'folds'), (results, 'summary')]:
        pd.testing.assert_frame_equal(frame, pd.read_csv(TABLES/f'sensitivity_{name}.csv'))
    trace = pd.read_csv(TABLES/'sensitivity_search.csv')
    original = {**json.loads((TABLES/'tuning_selected.json').read_text()),
                **json.loads((TABLES/'ablation_selected.json').read_text())}
    path = separate_changes(folds, trace, original)
    path.to_csv(TABLES/'sensitivity_refit.csv', index=False)
    path = path.set_index('model')
    s = results.set_index('model')
    positive = folds.pivot(index='fold', columns='model', values='positive_fit_mae')
    ablation = []
    for method in METHODS:
        with_grade = positive[method+'_'+FULL]
        without = positive[method+'_'+REDUCED]
        delta = without - with_grade
        ablation.append(dict(model=method, n=len(pos), mae_with=with_grade.mean(),
                             mae_without=without.mean(), delta_mae=delta.mean(),
                             folds_favoring_inclusion=int(delta.gt(0).sum())))
    pd.DataFrame(ablation).to_csv(TABLES/'sensitivity_ablation.csv', index=False)
    FIG.mkdir(exist_ok=True, parents=True)
    TEX.mkdir(exist_ok=True, parents=True)
    bias_plot(s)
    tex_rows('sensitivity.tex', [
        [name, f'{s.at[label,"all_fit_mae"]:.3f}', f'{path.at[label,"fixed_positive_mae"]:.3f}',
         f'{s.at[label,"positive_fit_mae"]:.3f}', f'{s.at[label,"mae_reduction"]:.3f}',
         f'{s.at[label,"positive_fit_rmse"]:.3f}'] for label,name in DISPLAY.items()])
    chosen = json.loads((TABLES/'sensitivity_selected.json').read_text())
    settings = []
    for spec, text in [('A_core', 'Positive A'), (FULL, 'Positive B'), (REDUCED, 'Positive B without grade')]:
        svr, rf = [chosen[m+'_'+spec]['params'] for m in ('SVR', 'RF')]
        settings.append([text, str(svr['C']), str(svr['epsilon']), str(svr['gamma']),
                         str(rf['max_depth'] or 'Unlimited'), str(rf['min_samples_leaf']),
                         str(rf['max_features'])])
    tex_rows('sensitivity_settings.tex', settings)
    macros = {'PosAbl'+r['model']: f"{r['delta_mae']:+.4f}" for r in ablation}
    macros.update(PosGap=f"{(positive['OLS_'+FULL]-positive['SVR_'+FULL]).mean():.3f}",
                  MatchedGap=f"{s.at['OLS_'+FULL,'all_fit_mae']-s.at['SVR_'+FULL,'all_fit_mae']:.3f}",
                  RetuneSVR=f"{path.at['SVR_'+FULL,'retuning_gain']:.4f}",
                  RetuneRF=f"{path.at['RF_'+FULL,'retuning_gain']:.4f}",
                  PosSVR=f"{s.at['SVR_'+FULL,'positive_fit_mae']:.3f}")
    (TEX/'sensitivity_numbers.tex').write_text(''.join(
        '\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in macros.items()))


if __name__ == '__main__':
    render()
