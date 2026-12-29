"""Five-fold out-of-fold predictions and full-development OLS diagnostics."""
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .audit import ALLOWED, C, CFG, LOCAL, TABLES, Y, prepare, require

SETS = CFG['feature_sets']
MODELS = {'Median': [], **{'OLS_'+k: v for k, v in SETS.items()}}
MAIN = 'OLS_B_extended'


def make_features(fields, family='ols'):
    require(bool(fields) and set(fields) <= ALLOWED, 'Feature outside enrollment allowlist')
    require(family in ('ols','svr','forest'), 'Unknown family')
    num = [c for c in fields if c in CFG['numeric_features']]
    cat = [c for c in fields if c in CFG['categorical_features']]
    require(set(fields) == set(num + cat), 'Missing feature type')
    encoder = OneHotEncoder(drop='first' if family == 'ols' else None,
                            handle_unknown='ignore', sparse_output=False)
    return ColumnTransformer([('numeric', StandardScaler() if family != 'forest' else 'passthrough', num),
                              ('categorical', encoder, cat)], remainder='drop')


def pipeline(fields):
    if not fields:
        return DummyRegressor(strategy=CFG['models']['median_baseline']['strategy'])
    return Pipeline([('prepare', make_features(fields)), ('model', LinearRegression())])


def design(z, fields):
    return z[fields] if fields else np.ones((len(z),1))


def scores(y, pred):
    return dict(mae=mean_absolute_error(y, pred), rmse=root_mean_squared_error(y, pred))


def cross_validate(train, fold):
    require(train.index.equals(fold.index) and train.index.is_unique, 'Check alignment')
    require(set(fold) == set(range(1, CFG['cross_validation']['n_splits']+1)), 'Training folds only')
    out = pd.DataFrame({'fold':fold, 'observed':train[Y]})
    rows, summaries = [], []
    for model, fields in MODELS.items():
        out[model] = np.nan
        for k in sorted(fold.unique()):
            fit, val = train.loc[fold.ne(k)], train.loc[fold.eq(k)]
            fitted = pipeline(fields).fit(design(fit, fields),fit[Y])
            unknown = pd.Series(False, index=val.index)
            for col in set(fields) & set(CFG['categorical_features']):
                unknown |= ~val[col].isin(fit[col])
            # Record the fallback explicitly. Under reference coding, unseen levels
            # map to the reference's zero vector. They never enter the vocabulary.
            with warnings.catch_warnings():
                if unknown.any():
                    warnings.filterwarnings('ignore', message='Found unknown categories.*', category=UserWarning)
                pred = fitted.predict(design(val, fields))
            out.loc[val.index,model] = pred
            rows.append(dict(model=model,fold=k,n_fit=len(fit),n_valid=len(val),
                             unseen_category_rows=int(unknown.sum()),
                             **scores(val[Y], pred)))
        require(np.isfinite(out[model]).all(), 'Incomplete predictions')
        part = pd.DataFrame([r for r in rows if r['model']==model])
        pooled = scores(train[Y], out[model])
        summaries.append(dict(model=model,n=len(train),mean_mae=part.mae.mean(),sd_mae=part.mae.std(),
                              mean_rmse=part.rmse.mean(),sd_rmse=part.rmse.std(),
                              pooled_mae=pooled['mae'],pooled_rmse=pooled['rmse'],
                              unseen_category_rows=int(part.unseen_category_rows.sum()),
                              below_scale=int(out[model].lt(0).sum()),above_scale=int(out[model].gt(20).sum())))
    return out, pd.DataFrame(rows), pd.DataFrame(summaries)


def residual_groups(out, train):
    rows = []
    for label, group in [('recorded grade', np.where(out.observed.eq(0),'zero','positive')),
                         ('course',train[C])]:
        for value, block in out.groupby(group):
            for model in MODELS:
                err = block[model] - block.observed
                rows.append(dict(group=label,level=value,model=model,n=len(block),
                                 mean_prediction=block[model].mean(), mean_signed_error=err.mean(),
                                 abs_error_share=err.abs().sum()/(out[model]-out.observed).abs().sum(),
                                 **scores(block.observed,block[model])))
    return pd.DataFrame(rows)


def influence(z):
    """Cook's D for the full development fit only. Never used for selection."""
    fields = SETS['B_extended']
    fitted = pipeline(fields).fit(z[fields], z[Y])
    prep = fitted.named_steps['prepare']
    lr = fitted.named_steps['model']
    X = np.column_stack([np.ones(len(z)),prep.transform(z[fields])])
    u, singular, _ = np.linalg.svd(X, full_matrices=False)
    rank = int((singular > singular[0]*max(X.shape)*np.finfo(float).eps).sum())
    leverage = (u[:,:rank]**2).sum(axis=1).clip(0, 1)
    r = z[Y].to_numpy()-fitted.predict(z[fields])
    s2 = np.dot(r, r)/(len(z)-rank)
    ok = leverage < 1-1e-10
    cook = np.full(len(z), np.nan)
    cook[ok] = r[ok]**2 * leverage[ok] / (rank*s2*(1-leverage[ok])**2)
    d = pd.DataFrame(dict(leverage=leverage, residual=r, cooks_d=cook,
                          high_leverage=leverage > 2*rank/len(z),
                          unit_leverage=~ok, review_cook=cook>4/len(z)), index=z.index)
    coef = pd.DataFrame({'term':['intercept', *prep.get_feature_names_out()],
                         'estimate':[lr.intercept_, *lr.coef_]})
    summary = dict(rank=rank,columns=X.shape[1],cutoff_cook=4/len(z),cutoff_leverage=2*rank/len(z),
                   high_leverage=int(d.high_leverage.sum()),unit_leverage=int((~ok).sum()),
                   review_cook=int(d.review_cook.sum()),max_cook=d.cooks_d.max())
    return d, coef, summary


def run():
    z, folds, info = prepare()
    out, details, comparison = cross_validate(z, folds)
    groups = residual_groups(out,z)
    diag, coef, summary = influence(z)
    out.to_csv(LOCAL/'oof_predictions.csv')
    diag.to_csv(LOCAL/'influence.csv')
    for df,name in [(details,'cv_folds'),(comparison,'cv_summary'),(groups,'oof_groups'),
                    (coef,'ols_coefficients'),(pd.DataFrame([summary]),'influence_summary')]:
        df.to_csv(TABLES/(name+'.csv'),index=False)
    return z, out, comparison, info


if __name__ == '__main__':
    print(run()[2].round(5).to_string(index=False))
