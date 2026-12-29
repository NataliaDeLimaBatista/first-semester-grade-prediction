"""Recheck the admission-grade ablation independently of the tuning code."""
import json
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

from src.audit import A, AGE, C, M, P, Q, LOCAL, ROOT, TABLES, Y
from src.ablation import FULL, REDUCED, METHODS, check_design
from src.ablation_results import paired_results
from src.nonlinear import SETS, development, parameters


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = pd.read_csv(TABLES/'ablation_summary.csv').set_index('model')
        cls.folds = pd.read_csv(TABLES/'ablation_folds.csv')
        cls.groups = pd.read_csv(TABLES/'ablation_groups.csv')
        cls.search = pd.read_csv(TABLES/'ablation_search.csv')
        cls.chosen = json.loads((TABLES/'ablation_selected.json').read_text())
        cls.assign = pd.read_csv(ROOT/'config/partitions.csv', index_col='row_id').validation_fold

    def test_exact_feature_difference(self):
        self.assertEqual(SETS[REDUCED], [C, P, Q, AGE, M])
        check_design(SETS[FULL], SETS[REDUCED])
        for wrong in [SETS[REDUCED]+[A], SETS[REDUCED][1:], SETS[REDUCED]+['Target']]:
            with self.assertRaises(ValueError):
                check_design(SETS[FULL], wrong)

    def test_reduced_grid_and_matched_folds(self):
        self.assertEqual(len(self.search),180)
        self.assertEqual(set(self.search.feature_set), {REDUCED})
        self.assertEqual(self.assign.eq(0).sum(),885)
        sizes = self.assign.value_counts()
        orig = json.loads((TABLES/'tuning_selected.json').read_text())
        for model in ('SVR', 'RF'):
            log = self.search[self.search.model.eq(model)]
            self.assertEqual(len(log),90)
            self.assertTrue(log.n_valid.eq(log.fold.map(sizes)).all())
            self.assertTrue((log.n_valid+log.n_fit).eq(3539).all())
            for i, params in enumerate(parameters(model),1):
                block = log[log.candidate.eq(i)]
                self.assertEqual(sorted(block.fold),[1,2,3,4,5])
                self.assertTrue(all(json.loads(p)==params for p in block.params))
            chosen = self.chosen[model+'_'+REDUCED]
            mae = log.groupby('candidate').mae.mean()
            self.assertEqual(chosen['candidate'],mae.idxmin())
            self.assertTrue(log.selected.equals(log.candidate.eq(mae.idxmin())))
            self.assertAlmostEqual(mae.min(),self.summary.loc[model,'mae_without'])
            self.assertEqual(chosen['params'],orig[model+'_'+FULL]['params'])

    def test_fold_means_and_group_contributions(self):
        for model in METHODS:
            sub = self.folds[self.folds.model.eq(model)]
            groups = self.groups[self.groups.model.eq(model)].set_index('group')
            row = self.summary.loc[model]
            self.assertEqual(groups.n.to_dict(), {'positive':2945, 'zero':594})
            self.assertEqual(sorted(sub.fold), [1,2,3,4,5])
            self.assertEqual(sub.n_valid.sum(),3539)
            self.assertEqual(row.students_closer_with + row.students_closer_without + row.ties,3539)
            for measure in ['mae','rmse']:
                diff = sub[measure+'_without']-sub[measure+'_with']
                np.testing.assert_allclose(diff, sub['delta_'+measure], atol=1e-12)
                self.assertAlmostEqual(diff.mean(), row['delta_'+measure])
                self.assertAlmostEqual(diff.mean(), groups[measure+'_contribution'].sum())
        np.testing.assert_allclose(self.summary.loc[['OLS','SVR','RF'],'delta_mae'],
                                   [0.01340701,0.01079423,-0.00718980],atol=1e-7)

    def test_independent_first_fold(self):
        if not (LOCAL/'ablation_predictions.csv').exists():
            self.skipTest('Run python -m src.ablation to generate the local student-level predictions')
        z, f = development()
        out = pd.read_csv(LOCAL/'ablation_predictions.csv', index_col='row_id')
        self.assertTrue(out.index.equals(self.assign[self.assign.gt(0)].index))
        self.assertTrue(out.fold.equals(f) and out.observed.equals(z[Y]))
        self.assertFalse(out.index.isin(self.assign[self.assign.eq(0)].index).any())
        self.assertTrue(np.isfinite(out.to_numpy()).all())
        bad = out.copy()
        bad.iloc[0,0] = 0
        with self.assertRaises(ValueError):
            paired_results(bad)
        train, val = z[f.ne(1)], z[f.eq(1)]
        # Manual indicator and scale construction, explicitly excluding the admission field.
        for model in METHODS:
            def matrix(frame):
                num = frame[[P,AGE]].to_numpy()
                if model != 'RF':
                    base = train[[P,AGE]].to_numpy()
                    num = (num-base.mean(axis=0))/base.std(axis=0)
                cats = [(frame[c]==v).to_numpy() for c in (C,Q,M)
                        for v in sorted(train[c].unique())[int(model=='OLS'):]]
                return np.column_stack([num,*cats])
            X, Xv = matrix(train),matrix(val)
            key = model+'_'+REDUCED
            if model=='OLS':
                coef = np.linalg.lstsq(np.column_stack([np.ones(len(train)),X]),train[Y],rcond=None)[0]
                pred = np.column_stack([np.ones(len(val)),Xv])@coef
            else:
                learner = SVR if model == 'SVR' else RandomForestRegressor
                pred = learner(**self.chosen[key]['params']).fit(X,train[Y]).predict(Xv)
            np.testing.assert_allclose(pred,out.loc[val.index,key],atol=1e-7)
            shift = (out[model+'_'+FULL]-out[key]).abs()
            self.assertEqual(shift.ge(1).sum(),self.summary.loc[model,'shifted_at_least_one'])

    def test_exploratory_repeats(self):
        seeds = pd.read_csv(TABLES/'ablation_forest_seeds.csv')
        np.testing.assert_allclose(seeds.delta_mae,seeds.mae_without-seeds.mae_with,atol=1e-12)
        table = seeds.pivot(index='seed', columns='fold', values='delta_mae')
        self.assertEqual(list(table.index),list(range(43,53)))
        self.assertEqual(list(table.columns),[1,2,3,4,5])
        self.assertTrue(np.isfinite(table.values).all())
        self.assertTrue(table.mean(axis=1).lt(0).all())
        signs = np.sign(self.folds.query("model=='RF'").sort_values('fold').delta_mae.to_numpy())
        self.assertTrue((np.sign(table.to_numpy())==signs).all())


if __name__ == '__main__':
    unittest.main()
