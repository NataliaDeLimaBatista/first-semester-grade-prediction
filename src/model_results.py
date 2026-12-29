"""Render the development comparison from saved fold results and predictions."""
import json
import numpy as np
import pandas as pd
from .audit import LOCAL, TABLES, Y, require
from .nonlinear import development, summarize
from .figures import TEX, FIG, TEAL, ORANGE, INK, axis, plt, save, tex_rows

LABELS = {'Median': 'Training median', 'OLS_A_core': 'OLS A', 'SVR_A_core': 'SVR A',
          'RF_A_core': 'Random forest A', 'OLS_B_extended': 'OLS B',
          'SVR_B_extended': 'SVR B', 'RF_B_extended': 'Random forest B'}
PRIMARY = ['Median', 'OLS_B_extended', 'RF_B_extended', 'SVR_B_extended']


def error_plot(errors):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.1))
    fig.subplots_adjust(wspace=.42)
    labels = ['Median', 'OLS', 'Forest', 'SVR']
    for ax, mask, title, color in [
        (axes[0], errors.le(1), 'A   Within one grade point', TEAL),
        (axes[1], errors.gt(10), 'B   Off by more than ten points', ORANGE)
    ]:
        axis(ax, title, 'x')
        shares = 100 * mask.mean()
        ax.barh(labels, shares, height=.60, color=color)
        ax.invert_yaxis()
        ax.set(xlim=(0, 65), xticks=[0, 20, 40, 60], xticklabels=['0%', '20%', '40%', '60%'])
        for y, val in enumerate(shares):
            ax.text(val+1.2, y, f'{val:.1f}%', va='center', color=INK, fontsize=10)
    save(fig, 'error_sizes')


def render():
    FIG.mkdir(exist_ok=True, parents=True)
    TEX.mkdir(exist_ok=True, parents=True)
    z, folds = development()
    out = pd.read_csv(LOCAL/'development_predictions.csv', index_col='row_id')
    require(out.fold.equals(folds) and out.observed.equals(z[Y]), 'Prediction alignment failed')
    scores = pd.read_csv(TABLES/'development_models.csv').set_index('model')
    pd.testing.assert_frame_equal(scores, summarize(out).set_index('model'), rtol=1e-10, atol=1e-10)
    winners = json.loads((TABLES/'tuning_selected.json').read_text())
    rows = []
    for key, label in LABELS.items():
        row = scores.loc[key]
        vals = [row.mean_mae, row.sd_mae, row.mean_rmse, row.zero_mae, row.positive_mae]
        rows.append([label, *[f'{x:.3f}' for x in vals], str(int(row.below_scale))])
    tex_rows('comparison.tex', rows)
    settings = []
    for suffix in ('A_core', 'B_extended'):
        sv = winners['SVR_'+suffix]['params']
        rf = winners['RF_'+suffix]['params']
        settings.append([suffix[0], str(sv['C']), str(sv['epsilon']), str(sv['gamma']),
                         str(rf['max_depth'] or 'Unlimited'), str(rf['min_samples_leaf']),
                         str(rf['max_features'])])
    tex_rows('settings.tex', settings)
    err = out[PRIMARY].sub(out.observed, axis=0).abs()
    error_plot(err)
    # Descriptive thresholds, defined after tuning. Never used to select a pipeline.
    sizes = pd.DataFrame({'within_one':err.le(1).sum(), 'over_ten':err.gt(10).sum(),
                          'over_ten_zero':err.loc[out.observed.eq(0)].gt(10).sum()})
    sizes.to_csv(TABLES/'development_error_sizes.csv', index_label='model')
    svr = scores.loc['SVR_B_extended']
    ols = scores.loc['OLS_B_extended']
    macros = {'MaeSVR':f'{svr.mean_mae:.3f}', 'MaeForest':f'{scores.loc["RF_B_extended","mean_mae"]:.3f}',
              'SvrGain':f'{100*(1-svr.mean_mae/ols.mean_mae):.1f}',
              'SvrLarge':sizes.loc['SVR_B_extended','over_ten'],
              'SvrLargeZero':sizes.loc['SVR_B_extended','over_ten_zero'],
              'OlsLarge':sizes.loc['OLS_B_extended','over_ten'],
              'NegSVR':int(svr.below_scale)}
    (TEX/'model_numbers.tex').write_text(''.join(
        r'\newcommand{'+chr(92)+k+'}{'+str(v)+'}\n' for k,v in macros.items()))


if __name__ == '__main__':
    render()
