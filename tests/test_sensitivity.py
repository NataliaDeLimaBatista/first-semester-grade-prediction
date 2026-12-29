"""Independently verify the positive subset, matched comparisons and model lock."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

from src.audit import A, AGE, C, CFG, LOCAL, M, P, Q, RAW, TABLES, Y
from src.freeze_models import LOCK, PARTITIONS, manifest, verify_lock
from src.sensitivity import LABELS, eligible, paired_scores, primary_predictions


class SensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ids = pd.read_csv(PARTITIONS, index_col='row_id').validation_fold
        cls.fold = ids[ids.ne(0)]
        columns = [A, C, P, Q, AGE, M, Y]
        # Parse only development rows, retaining the original row positions.
        raw = pd.read_csv(RAW, sep=CFG['delimiter'], usecols=columns,
                          skiprows=(ids.index[ids.eq(0)]+1).tolist())
        raw.index = cls.fold.index
        cls.z = raw[columns]
        cls.positive, cls.pfold = eligible(cls.z, cls.fold)
        cls.summary = pd.read_csv(TABLES/'sensitivity_summary.csv').set_index('model')
        cls.folds = pd.read_csv(TABLES/'sensitivity_folds.csv')
        cls.trace = pd.read_csv(TABLES/'sensitivity_search.csv')
        cls.lock = json.loads(LOCK.read_text())

    def test_original_assignments_and_exclusions(self):
        self.assertEqual([598,581,589,594,583], self.pfold.value_counts().sort_index().tolist())
        self.assertTrue(self.pfold.equals(self.fold[self.z[Y] > 0]))
        self.assertEqual(len(self.positive), 2945)
        self.assertTrue(self.trace.n_valid.eq(self.trace.fold.map(self.pfold.value_counts())).all())
        self.assertTrue((self.trace.n_fit+self.trace.n_valid).eq(2945).all())
        bad = self.fold.copy()
        bad.loc[self.z[Y].eq(0)] = 0
        with self.assertRaisesRegex(ValueError, 'Development folds only'):
            eligible(self.z, bad)
        with self.assertRaisesRegex(ValueError, 'Misaligned'):
            eligible(self.z, self.fold.iloc[::-1])

    def test_lock_matches_all_grids_and_rejects_changes(self):
        self.assertEqual(len(self.trace), 540)
        self.assertEqual(self.trace.selected.sum(), 30)
        with patch('src.freeze_models.development', return_value=(self.z, self.fold)):
            computed = manifest()
        verify_lock(computed)
        self.assertEqual(computed['primary']['n_fit'], 3539)
        self.assertEqual(computed['sensitivity']['n_fit'], 2945)
        self.assertEqual(computed['evaluation']['n_reserved'], 885)
        computed['sensitivity']['parameters']['SVR_B_extended']['C'] = 999
        with self.assertRaisesRegex(ValueError, 'Changed inputs'):
            verify_lock(computed)

    def test_validation_predictions_and_fold_means(self):
        file = LOCAL/'sensitivity_predictions.csv'
        if not file.exists():
            self.skipTest('Run the sensitivity analysis to generate local predictions')
        pred = pd.read_csv(file, index_col='row_id')
        self.assertTrue(pred.fold.equals(self.pfold))
        self.assertTrue(pred.observed.equals(self.positive[Y]))
        full = primary_predictions(self.z, self.fold)
        with self.assertRaisesRegex(ValueError, 'Unmatched'):
            paired_scores(full, pred.iloc[1:])
        for model in LABELS:
            d = self.folds[self.folds.model == model].set_index('fold')
            for kind, source in [('positive', pred), ('all', full.loc[pred.index])]:
                error = source[model]-pred.observed
                for name, values in [('mae', error.abs().groupby(self.pfold).mean()),
                                     ('rmse', np.sqrt(error.pow(2).groupby(self.pfold).mean())),
                                     ('bias', error.groupby(self.pfold).mean())]:
                    key = kind + '_fit_' + name
                    np.testing.assert_allclose(values, d[key], atol=1e-10)
                    self.assertAlmostEqual(values.mean(), self.summary.at[model, key])
        for k in range(1, 6):
            median = pred.loc[pred.fold != k, 'observed'].median()
            np.testing.assert_allclose(pred.loc[pred.fold == k, 'Median'], median)

    def test_rebuild_first_positive_fold(self):
        train, val = self.positive[self.pfold.ne(1)], self.positive[self.pfold.eq(1)]
        for family in ['OLS', 'SVR', 'RF']:
            label = family+'_B_extended'
            def make_design(x):
                num = x[[A, P, AGE]].to_numpy()
                if family == 'SVR':
                    ref = train[[A, P, AGE]].to_numpy()
                    num = (num - ref.mean(axis=0))/ref.std(axis=0)
                cols = [(x[c]==v).to_numpy() for c in [C,Q,M]
                        for v in sorted(train[c].unique())[int(family == 'OLS'):]]
                return np.column_stack([num, *cols])
            X, V = make_design(train), make_design(val)
            if family == 'OLS':
                coef = np.linalg.lstsq(np.c_[np.ones(len(X)), X], train[Y], rcond=None)[0]
                prediction = np.c_[np.ones(len(V)), V] @ coef
            else:
                params = self.lock['sensitivity']['parameters'][label]
                model = SVR(**params) if family == 'SVR' else RandomForestRegressor(**params)
                prediction = model.fit(X, train[Y]).predict(V)
            row = self.folds[(self.folds.model==label) & self.folds.fold.eq(1)].iloc[0]
            self.assertAlmostEqual(np.abs(prediction-val[Y]).mean(), row.positive_fit_mae, places=7)
            self.assertAlmostEqual(np.sqrt(np.mean((prediction-val[Y])**2)), row.positive_fit_rmse, places=7)

    def test_retuning_path_and_admission_sign(self):
        results = pd.read_csv(TABLES/'sensitivity_refit.csv').set_index('model')
        self.assertEqual(list(results.index), LABELS)
        total = results.refit_gain + results.retuning_gain
        np.testing.assert_allclose(total, self.summary.mae_reduction)
        for label, par in self.lock['primary']['parameters'].items():
            method, spec = label.split('_',1)
            trial = self.trace[(self.trace.model==method) & (self.trace.feature_set==spec)]
            fixed = trial[trial.params.map(lambda x: json.loads(x)==par)]
            self.assertAlmostEqual(fixed.mae.mean(), results.at[label,'fixed_positive_mae'])
            self.assertAlmostEqual(trial.groupby('candidate').mae.mean().min(),
                                   results.at[label,'retuned_positive_mae'])
        for row in pd.read_csv(TABLES/'sensitivity_ablation.csv').itertuples():
            scores = self.folds.pivot(index='fold', columns='model', values='positive_fit_mae')
            diff = scores[row.model+'_B_without_admission'] - scores[row.model+'_B_extended']
            self.assertAlmostEqual(diff.mean(), row.delta_mae)
            self.assertEqual((diff>0).sum(), row.folds_favoring_inclusion)


if __name__ == '__main__':
    unittest.main()
