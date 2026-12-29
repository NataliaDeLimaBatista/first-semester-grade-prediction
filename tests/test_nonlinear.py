"""Check fold isolation, the full tuning trace and the selected predictions."""
import json
import unittest
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from src.audit import A, P, AGE, C, M, Q, LOCAL, Y, TABLES, load_release, freeze
from src.nonlinear import development, estimator, evaluate, parameters, INPUTS, FAMILIES, SETS, FOLDS


class NonlinearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if (LOCAL/'development.csv').exists():
            cls.z, cls.fold = development()
        else:
            # A fresh checkout contains only the raw data and fixed fold assignments.
            records = load_release()[0]
            ids = freeze(records)
            cls.fold = ids.loc[ids.gt(0)]
            cls.z = records.loc[cls.fold.index, SETS['B_extended'] + [Y]]
        cls.trace = pd.read_csv(TABLES/'tuning_folds.csv')
        cls.winners = json.loads((TABLES/'tuning_selected.json').read_text())
        cls.summary = pd.read_csv(TABLES/'development_models.csv').set_index('model')

    def test_fold_and_predictor_guards(self):
        self.assertEqual(self.fold.value_counts().sort_index().tolist(), [708,708,708,708,707])
        self.assertEqual(len(self.z), 3539)
        fold = self.fold.copy()
        fold.iloc[0] = 0
        for family in FAMILIES:
            par = parameters(family)[0]
            with self.assertRaisesRegex(ValueError, 'Development folds only'):
                evaluate(self.z, fold, family, SETS['A_core'], par)
            with self.assertRaisesRegex(ValueError, 'allowlist'):
                estimator(family, [A, C, Y], par)

    def test_grid_coverage_and_selection(self):
        self.assertEqual(len(self.trace), 360)
        for family in FAMILIES:
            grid = parameters(family)
            self.assertEqual(len(grid), 18)
            for feature_set in INPUTS:
                label = family+'_'+feature_set
                t = self.trace.query('model == @family and feature_set == @feature_set')
                self.assertEqual(len(t), 90)
                self.assertTrue(t.n_fit.add(t.n_valid).eq(len(self.z)).all())
                self.assertTrue(t.n_valid.eq(t.fold.map(self.fold.value_counts())).all())
                for i, param in enumerate(grid, 1):
                    part = t[t.candidate.eq(i)]
                    self.assertEqual(sorted(part.fold), list(FOLDS))
                    self.assertTrue(all(json.loads(v) == param for v in part.params))
                means = t.groupby('candidate').mae.mean()
                chosen = self.winners[label]
                self.assertEqual(chosen['candidate'], means.idxmin())
                self.assertEqual(chosen['params'], grid[means.idxmin()-1])
                self.assertTrue(t.selected.equals(t.candidate.eq(means.idxmin())))
                self.assertAlmostEqual(means.min(), self.summary.loc[label,'mean_mae'])
                self.assertAlmostEqual(t[t.selected].rmse.mean(), self.summary.loc[label,'mean_rmse'])

    def test_pooled_and_fold_errors(self):
        predictions = LOCAL/'development_predictions.csv'
        if not predictions.exists():
            self.skipTest('Generate local predictions with python -m src.nonlinear')
        out = pd.read_csv(predictions, index_col='row_id')
        self.assertTrue(out.fold.equals(self.fold))
        self.assertTrue(out.observed.equals(self.z[Y]))
        np.testing.assert_array_equal(out.columns[2:], self.summary.index)
        for label, row in self.summary.iterrows():
            err = (out[label] - out.observed).abs()
            self.assertTrue(np.isfinite(err).all())
            self.assertAlmostEqual(err.mean(), row.pooled_mae)
            self.assertAlmostEqual(err[out.observed.eq(0)].mean(), row.zero_mae)
            self.assertAlmostEqual(err[out.observed.gt(0)].mean(), row.positive_mae)
            self.assertAlmostEqual(err.groupby(self.fold).mean().mean(), row.mean_mae)
            self.assertAlmostEqual(np.sqrt(err.pow(2).groupby(self.fold).mean()).mean(), row.mean_rmse)

    def test_independent_first_fold(self):
        # Rebuild numeric and indicator features without the production pipeline.
        train = self.z[self.fold.ne(1)]
        val = self.z[self.fold.eq(1)]
        for family in FAMILIES:
            par = self.winners[family+'_B_extended']['params']
            def design(frame):
                cols = [A, P, AGE]
                num = frame[cols].to_numpy()
                if family == 'SVR':
                    fit = train[cols].to_numpy()
                    num = (num-fit.mean(axis=0))/fit.std(axis=0)
                indicators = [(frame[c]==v).to_numpy() for c in [C,Q,M] for v in sorted(train[c].unique())]
                return np.column_stack([num, *indicators])
            model = SVR(**par) if family == 'SVR' else RandomForestRegressor(**par)
            pred = model.fit(design(train),train[Y]).predict(design(val))
            row = self.trace.query("model == @family and feature_set == 'B_extended' and selected and fold == 1").iloc[0]
            self.assertAlmostEqual(np.abs(pred-val[Y]).mean(), row.mae, places=6)
            self.assertAlmostEqual(np.sqrt(np.mean((pred-val[Y])**2)), row.rmse, places=6)


if __name__ == '__main__':
    unittest.main()
