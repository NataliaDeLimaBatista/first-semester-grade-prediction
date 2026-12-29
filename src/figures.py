"""Rebuild figures and table fragments from the same development predictions."""
import os
import numpy as np
import pandas as pd
from .audit import ROOT, LOCAL, TABLES, Y, A, P, AGE
from .baselines import MAIN, run

os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'results/tmp/mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

TEAL, INK, ORANGE, MUTED = '#00756B', '#16354B', '#B75322', '#486476'
FIG = ROOT/'reports/figures'
TEX = ROOT/'reports/tables'
plt.rcParams.update({'font.size':10, 'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False, 'axes.edgecolor':'#BCCBD0','axes.labelcolor':INK,
                     'axes.titleweight':'bold','axes.titlesize':11, 'text.color':INK,
                     'xtick.color':MUTED,'ytick.color':MUTED,'xtick.major.size':0,'ytick.major.size':0,
                     'pdf.fonttype':42})


def axis(ax, title, direction='y'):
    ax.set_title(title,loc='left',pad=10)
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color='#E0E8EB', lw=.8)


def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.05,
                metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight',pad_inches=.05,dpi=170)
    plt.close(fig)


def distributions(train):
    fig, ax = plt.subplots(1,2,figsize=(9,2.65),gridspec_kw={'width_ratios':[1.25,1]})
    fig.subplots_adjust(wspace=.34)
    y=train[Y]
    axis(ax[0], 'A   Recorded semester grade')
    _,_,bars=ax[0].hist(y,bins=np.arange(-.25,20.5,.5),color=TEAL,rwidth=.92)
    bars[0].set_color(ORANGE)
    ax[0].text(.7, (y==0).sum()*.90, f'{(y==0).sum()} zeros',color=ORANGE,weight='bold')
    ax[0].set(xticks=range(0,21,4),xlim=(-.65,20.3),xlabel='Grade points (0–20)',ylabel='Students')
    axis(ax[1], 'B   Age at enrollment')
    vals=train[AGE].value_counts().sort_index()
    ax[1].bar(vals.index,vals,width=.92,color=np.where(vals.index>34,ORANGE,TEAL))
    ax[1].axvline(34.5,color=ORANGE,linestyle='--',lw=1)
    ax[1].text(36,vals.max()*.82, f'{(train[AGE]>34).sum()} over 34',color=ORANGE,weight='bold')
    ax[1].set(xlim=(16,72),xticks=[17,25,34,45,55,65],xlabel='Age in years',ylabel='Students')
    save(fig,'distributions')


def boxplots(train):
    fig,axes=plt.subplots(1,3,figsize=(10,2.25))
    fig.subplots_adjust(wspace=.29)
    for ax,field,title in zip(axes,[A,P,AGE],['Admission grade','Prior grade','Age at enrollment']):
        axis(ax,title,'x')
        ax.boxplot(train[field],orientation='horizontal',widths=.46,patch_artist=True,
                   boxprops=dict(facecolor='#C5E6E1',edgecolor=TEAL),
                   medianprops=dict(color=INK,lw=2),whiskerprops=dict(color=TEAL),
                   capprops=dict(color=TEAL),flierprops=dict(marker='o',markerfacecolor='none',
                   markersize=4,markeredgecolor=ORANGE,alpha=.55))
        ax.set(yticks=[],xlabel='Years' if field==AGE else 'Grade points (0–200)')
        ax.xaxis.set_major_locator(MaxNLocator(5))
    save(fig,'predictor_boxplots')


def predictions(out):
    fig,axes=plt.subplots(1,2,figsize=(9,3.0))
    fig.subplots_adjust(wspace=.31)
    axis(axes[0],'A   Observed and predicted grades')
    axis(axes[1],'B   Residuals by prediction')
    axes[0].plot([0,20],[0,20],color=INK,linestyle='--',lw=1)
    axes[1].axhline(0,color=INK,linestyle='--',lw=1)
    for mask,color in [(out.observed>0, TEAL),(out.observed==0,ORANGE)]:
        y, fit=out.observed[mask],out[MAIN][mask]
        axes[0].scatter(y,fit,s=7,color=color,alpha=.25,linewidths=0,rasterized=True)
        axes[1].scatter(fit,y-fit,s=7,color=color,alpha=.25,linewidths=0,rasterized=True)
    axes[0].set(xlabel='Observed grade', ylabel='Predicted grade',xticks=range(0,21,5),
                xlim=(-1,20.25),ylim=(-5,20.5))
    axes[1].set(xlabel='Predicted grade',ylabel='Observed minus predicted',xticks=range(-5,18,5))
    save(fig,'ols_diagnostics')


def tex_rows(name, rows):
    # Each fragment is included inside a booktabs table.
    (TEX/name).write_text(''.join(' & '.join(row)+r' \\'+'\n' for row in rows))


def render(train,out,comparison,info):
    FIG.mkdir(exist_ok=True,parents=True)
    TEX.mkdir(exist_ok=True,parents=True)
    distributions(train)
    boxplots(train)
    predictions(out)
    summary=pd.read_csv(TABLES/'training_summary.csv')
    groups=pd.read_csv(TABLES/'oof_groups.csv')
    inf=pd.read_csv(TABLES/'influence_summary.csv').iloc[0]
    names=['Admission grade','Prior grade','Age (years)','Semester grade','Positive only']
    tex_rows('fences.tex',[[names[i],f'{row.q1:.2f}', f'{row.median:.2f}',f'{row.q3:.2f}',
                            f'{row.lower:.2f}',f'{row.upper:.2f}',str(row.below),str(row.above)]
                           for i,row in enumerate(summary.itertuples())])
    labels=['Training median','OLS A','OLS B','OLS B without admission']
    tex_rows('baselines.tex',[[labels[i],f'{r.mean_mae:.3f}',f'{r.sd_mae:.3f}',f'{r.mean_rmse:.3f}',
                              f'{r.sd_rmse:.3f}',str(r.below_scale)]
                             for i,r in enumerate(comparison.itertuples())])
    by=groups[groups.group=='recorded grade'].set_index(['level','model'])
    tex_rows('groups.tex',[[level.title(),f'{by.loc[(level,MAIN),"n"]:,}',
                            *[f'{by.loc[(level,m),"mae"]:.3f}' for m in ('Median',MAIN)],
                            f'{100*by.loc[(level,MAIN),"abs_error_share"]:.1f}'+r'\%']
                            for level in ('zero','positive')])
    m=comparison.set_index('model').mean_mae
    flagged=pd.read_csv(LOCAL/'iqr_flags.csv')
    ids=flagged.loc[flagged.field.isin([A,P,AGE]),'row_id']
    influence=pd.read_csv(LOCAL/'influence.csv')
    both=(influence.row_id.isin(ids)&influence.review_cook).sum()
    n=len(train)
    # Positive differences mean that OLS B is closer. The two contributions
    # sum to the pooled MAE gain, with every student weighted equally.
    d = (out.observed-out.Median).abs() - (out.observed-out[MAIN]).abs()
    zero = out.observed.eq(0)
    contribution = [d[zero].sum()/n, d[~zero].sum()/n]
    if not np.isclose(sum(contribution), d.mean()):
        raise ValueError('Subgroup contributions do not reconcile')
    fold_mae = pd.read_csv(TABLES/'cv_folds.csv').pivot(index='fold',columns='model',values='mae')
    diffs = fold_mae.OLS_B_without_admission-fold_mae[MAIN]
    tex_rows('folds.tex',[[str(k), str(int(out.fold.eq(k).sum())), f'{r["Median"]:.3f}',
                           f'{r["OLS_B_without_admission"]:.3f}', f'{r[MAIN]:.3f}',
                           f'${diffs.loc[k]:+.4f}$'] for k,r in fold_mae.iterrows()])
    macros={'CloserOLS':f'{int(d.gt(0).sum()):,}', 'CloserMedian':f'{int(d.lt(0).sum()):,}',
            'Ties':int(d.eq(0).sum()), 'ZeroGain':f'{contribution[0]:.3f}',
            'PositiveCost':f'{-contribution[1]:.3f}', 'PooledGain':f'{d.mean():.3f}',
            'PriorGradeRho':f'{train[A].corr(train[P],method="spearman"):.3f}',
            'Ntrain':f'{n:,}','Ntest':info['test_rows'],'Nzero':info['training_zeros'],
            'ZeroPct':f'{100*info["training_zeros"]/n:.1f}', 'Npositive':f'{info["training_positive"]:,}',
            'Nflags':info['training_rows_flagged_any_input'], 'Nboth':both,
            'Ncook':int(inf.review_cook),'Nunit':int(inf.unit_leverage),'Nlev':int(inf.high_leverage),
            'RankDesign':int(inf['rank']), 'MaeBase':f'{m["Median"]:.3f}', 'MaeOLS':f'{m[MAIN]:.3f}',
            'Gain':f'{100*(1-m[MAIN]/m["Median"]):.2f}', 'DeltaMAE':f'{m["Median"]-m[MAIN]:.3f}',
            'DeltaAdmission':f'{m["OLS_B_without_admission"]-m[MAIN]:.3f}',
            'PctErrZero':f'{100*by.loc[("zero",MAIN),"abs_error_share"]:.1f}',
            'NegOLS':int(out[MAIN].lt(0).sum()),'MinOLS':f'{out[MAIN].min():.2f}'}
    (TEX/'numbers.tex').write_text(''.join(r'\newcommand{'+chr(92)+k+'}{'+str(v)+'}\n' for k,v in macros.items()))


if __name__ == '__main__':
    render(*run())
