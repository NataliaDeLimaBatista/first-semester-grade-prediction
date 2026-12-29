"""Validate the immutable UCI release, freeze membership and screen training rows."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'config/experiment.json').read_text())
RAW = ROOT / CFG['data_file']
LOCAL = ROOT / 'data/processed'
TABLES = ROOT / 'results/tables'
Y = CFG['target']
A = 'Admission grade'
P = 'Previous qualification (grade)'
AGE = 'Age at enrollment'
Q = 'Previous qualification'
M = 'Application mode'
C = 'Course'
BINARY = ['Daytime/evening attendance', 'Displaced', 'Educational special needs',
          'Debtor', 'Tuition fees up to date', 'Gender', 'Scholarship holder', 'International']
NOMINAL = ['Marital status', M, C, Q, 'Nacionality', "Mother's qualification",
           "Father's qualification", "Mother's occupation", "Father's occupation", 'Target']
CODES = {
    C: [33,171,8014,9003,9070,9085,9119,9130,9147,9238,9254,9500,9556,9670,9773,9853,9991],
    Q: [1,2,3,4,5,6,9,10,12,14,15,19,38,39,40,42,43],
    M: [1,2,5,7,10,15,16,17,18,26,27,39,42,43,44,51,53,57],
}
# Explicit allowlist. A change in configuration must never quietly admit later variables.
ALLOWED = {C, Q, M, A, P, AGE}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def role(col):
    if col == Y:
        return 'response'
    if col in ALLOWED:
        return 'enrollment predictor'
    if col == 'Target' or col.startswith('Curricular units'):
        return 'excluded: post-enrollment'
    return 'excluded: outside protocol'


def kind(col):
    if col in BINARY:
        return 'binary'
    if col in NOMINAL:
        return 'nominal'
    if col == 'Application order':
        return 'ordinal'
    if col == AGE:
        return 'integer years'
    if col.endswith('(grade)') or col == A:
        return 'quantitative grade'
    if col.startswith('Curricular units'):
        return 'count'
    if col in ('Inflation rate', 'GDP', 'Unemployment rate'):
        return 'quantitative context'
    raise ValueError(f'Unclassified column {col}')


def validate(x):
    checks = {}
    def check(label, valid):
        checks[label] = int((~valid).sum())
    for col in BINARY:
        check(col + ' in {0,1}', x[col].isin([0, 1]))
    for col, codes in CODES.items():
        check(col + ' in UCI code list', x[col].isin(codes))
    check('Application order in [0,9]', x['Application order'].between(0, 9))
    check('Marital status in [1,6]', x['Marital status'].isin(range(1, 7)))
    check('Positive age in whole years', x[AGE].gt(0) & x[AGE].mod(1).eq(0))
    check('Published outcome labels', x.Target.isin(['Graduate', 'Dropout', 'Enrolled']))
    for col in (A, P):
        check(col + ' in [0,200]', x[col].between(0, 200))
    for col in x:
        if kind(col) == 'count':
            check(col + ' nonnegative integer', x[col].ge(0) & x[col].mod(1).eq(0))
    for term in ('1st', '2nd'):
        prefix = f'Curricular units {term} sem '
        check(term + ' grade in [0,20]', x[prefix+'(grade)'].between(0, 20))
        for field in ('approved', 'credited'):
            check(term + ' ' + field + ' <= enrolled',
                  x[prefix+f'({field})'].le(x[prefix+'(enrolled)']))
    return pd.Series(checks, name='violations').rename_axis('check')


def load_release():
    prior = json.loads((ROOT/'data/audit/initial_data_audit.json').read_text())
    sha = hashlib.sha256(RAW.read_bytes()).hexdigest()
    require(sha == prior['sha256_csv'], 'CSV changed. Review its provenance before continuing.')
    x = pd.read_csv(RAW, sep=CFG['delimiter'], encoding='utf-8-sig')
    x.index.name = 'row_id'  # zero-based source order, not a student identifier
    renamed = {c:c.strip() for c in x if c != c.strip()}
    x.columns = x.columns.str.strip()
    require(x.columns.is_unique, 'Duplicate headers after trimming')
    require(set(CFG['feature_sets']['B_extended']) == ALLOWED, 'Check predictor allowlist')
    require(all(set(v) <= ALLOWED for v in CFG['feature_sets'].values()), 'Unexpected predictor')
    blank = x.isna() | x.astype(str).apply(lambda c: c.str.strip().eq(''))
    require(np.isfinite(x.drop(columns='Target').to_numpy(dtype=float)).all(), 'Nonfinite numeric value')
    y = x[Y]
    none = x['Curricular units 1st sem (approved)'].eq(0)
    stats = dict(rows=len(x), columns=len(x.columns), empty_cells=int(blank.sum().sum()),
                 exact_duplicate_rows=int(x.duplicated().sum()), target_counts=x.Target.value_counts().to_dict(),
                 grade_zero=int(y.eq(0).sum()), grade_positive=int(y.gt(0).sum()),
                 grade_zero_and_no_approved=int((y.eq(0) & none).sum()),
                 grade_zero_and_some_approved=int((y.eq(0) & ~none).sum()),
                 grade_positive_and_no_approved=int((y.gt(0) & none).sum()),
                 grade_positive_min=float(y[y.gt(0)].min()), grade_max=float(y.max()),
                 course_counts={str(k):int(v) for k,v in x[C].value_counts().items()}, sha256_csv=sha)
    require(stats == prior, 'Mismatch with December 11 audit. Inspect release before modeling.')
    checks = validate(x)
    require(not checks.any(), f'Domain violations: {checks[checks>0].to_dict()}')
    # UCI code 34 denotes "unknown" for these two excluded fields.
    unknown = {c:int(x[c].eq(34).sum()) for c in ["Mother's qualification","Father's qualification"]}
    info = dict(**stats, trimmed_headers=renamed, unknown_qualification_code_34=unknown,
                checks=int(len(checks)), violations=int(checks.sum()), rows_removed=0, cells_imputed=0)
    dictionary = pd.DataFrame([dict(field=c, storage=str(x[c].dtype), semantic_type=kind(c),
                             role=role(c), missing=int(blank[c].sum()), distinct=int(x[c].nunique()),
                             unknown_code_34=unknown.get(c, '')) for c in x])
    return x, info, dictionary, checks


def freeze(x, path=ROOT/'config/partitions.csv'):
    split = CFG['split']
    cv = CFG['cross_validation']
    train, test = train_test_split(x.index, test_size=split['test_size'],
                                   random_state=split['random_state'], stratify=x[split['stratify_by']])
    train = train.sort_values()
    require(len(train.intersection(test)) == 0 and len(train)+len(test) == len(x), 'Invalid split')
    folds = StratifiedKFold(n_splits=cv['n_splits'], shuffle=cv['shuffle'], random_state=cv['random_state'])
    # 0 is the final holdout. Positive integers are validation-fold IDs.
    ids = pd.Series(0, index=x.index, name='validation_fold', dtype=int)
    for fold, (_, va) in enumerate(folds.split(train, x.loc[train,cv['stratify_by']]), 1):
        ids.loc[train[va]] = fold
    require(ids.loc[train].gt(0).all() and ids.loc[test].eq(0).all(), 'Fold mismatch')
    if path.exists():
        old = pd.read_csv(path, index_col='row_id')['validation_fold']
        require(ids.equals(old), 'Frozen membership changed. Do not overwrite the existing split.')
    else:
        ids.to_csv(path)
    return ids


def screen(train):
    """Descriptive flags only. Neither the fences nor flags are features or filters."""
    rows, log = [], []
    for field in [A, P, AGE, Y, 'Positive grades only']:
        z = train.loc[train[Y] > 0,Y] if field == 'Positive grades only' else train[field]
        q1, med, q3 = z.quantile([.25, .5, .75], interpolation='linear')
        iqr = q3 - q1
        low, high = q1-1.5*iqr, q3+1.5*iqr
        outside = (z < low) | (z > high)
        rows.append(dict(field=field,n=len(z),minimum=z.min(),q1=q1,median=med,q3=q3,
                         maximum=z.max(),mean=z.mean(),sd=z.std(),iqr=iqr,lower=low,upper=high,
                         below=int((z<low).sum()),above=int((z>high).sum()),flagged=int(outside.sum()),
                         flagged_zeros=int((outside & z.eq(0)).sum())))
        flagged = z[outside]
        log.append(pd.DataFrame(dict(row_id=flagged.index,field=field,value=flagged.values,
                                    side=np.where(flagged < low,'below','above'),lower=low,upper=high)))
    return pd.DataFrame(rows), pd.concat(log, ignore_index=True)


def prepare():
    for folder in (LOCAL, TABLES):
        folder.mkdir(parents=True, exist_ok=True)
    x, info, dictionary, checks = load_release()
    fold = freeze(x)
    train = x.loc[fold.gt(0)].copy()
    summary, flags = screen(train)
    cats = pd.concat([train.groupby(c).size().rename_axis('code').reset_index(name='training_n')
                      .assign(field=c) for c in CFG['categorical_features']], ignore_index=True)
    cats['training_share'] = cats.training_n / len(train)
    repeated = train.duplicated(subset=CFG['feature_sets']['B_extended'], keep=False)
    info.update(training_rows=len(train), test_rows=int(fold.eq(0).sum()),
                training_zeros=int(train[Y].eq(0).sum()), training_positive=int(train[Y].gt(0).sum()),
                training_rows_sharing_predictor_profile=int(repeated.sum()),
                training_rows_flagged_any_input=int(flags.loc[flags.field.isin([A,P,AGE]),'row_id'].nunique()))
    (TABLES/'audit.json').write_text(json.dumps(info, indent=2, ensure_ascii=False)+'\n')
    checks.to_csv(TABLES/'validation.csv')
    dictionary.to_csv(TABLES/'data_dictionary.csv', index=False)
    summary.to_csv(TABLES/'training_summary.csv', index=False)
    cats.to_csv(TABLES/'training_categories.csv', index=False)
    flags.to_csv(LOCAL/'iqr_flags.csv', index=False)
    x.to_csv(LOCAL/'cleaned.csv')
    # Return a strictly restricted frame to all downstream exploration and modeling.
    z = train[CFG['feature_sets']['B_extended']+[Y]]
    z.to_csv(LOCAL/'development.csv')
    return z, fold.loc[z.index], info


if __name__ == '__main__':
    print(prepare()[2])
