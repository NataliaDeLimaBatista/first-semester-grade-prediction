"""Cross-check the locked test comparison against the original release."""
import unittest

import numpy as np
import pandas as pd

from src.audit import A, AGE, C, CFG, LOCAL, M, P, Q, RAW, TABLES, Y
from src.freeze_models import PARTITIONS
from src.holdout import CORE, LABELS, load_test, paired_bootstrap, predict


class TestEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ids = pd.read_csv(PARTITIONS, index_col='row_id').validation_fold
        raw = pd.read_csv(RAW, sep=CFG['delimiter']).rename_axis('row_id')
        cls.train = raw.loc[ids[ids.ne(0)].index]
        cls.test = raw.loc[ids[ids.eq(0)].index]
        cls.scores = pd.read_csv(TABLES/'test_scores.csv').set_index(['cohort', 'model'])

    def predictions(self, cohort):
        path = LOCAL/f'test_{cohort}.csv'
        if not path.exists():
            self.skipTest('Run python -m src.holdout to recreate local predictions')
        return pd.read_csv(path, index_col='row_id')

    def test_membership_and_no_target_in_features(self):
        self.assertFalse(self.train.index.intersection(self.test.index).size)
        self.assertEqual((len(self.train),len(self.test),self.test[C].nunique()), (3539,885,17))
        self.assertEqual((self.train[Y].eq(0).sum(),self.test[Y].eq(0).sum()), (594,124))
        selected = load_test()
        pd.testing.assert_frame_equal(selected, self.test[selected.columns], check_exact=True)
        with self.assertRaisesRegex(ValueError, 'Enrollment fields only'):
            predict({}, selected)

    def test_median_and_independent_least_squares(self):
        for cohort in ('primary','sensitivity'):
            pred = self.predictions(cohort)
            train, test = self.train, self.test
            if cohort == 'sensitivity':
                train, test = train[train[Y].gt(0)], test[test[Y].gt(0)]
            self.assertTrue(pred.index.equals(test.index) and pred.observed.equals(test[Y]))
            self.assertTrue(pred.program.equals(test[C]))
            np.testing.assert_allclose(pred.Median, np.median(train[Y]))
            # Solve in the original scale with reference indicators learned only on train.
            def design(x):
                return np.column_stack([np.ones(len(x)), x[[A, P, AGE]].to_numpy(),
                                        *[x[c].eq(v).to_numpy() for c in (C, Q, M)
                                          for v in sorted(train[c].unique())[1:]]])
            beta = np.linalg.lstsq(design(train), train[Y], rcond=None)[0]
            np.testing.assert_allclose(design(test) @ beta, pred.OLS_B_extended, atol=1e-8)

    def test_individual_scores_and_errors(self):
        primary, restricted = self.predictions('primary'), self.predictions('sensitivity')
        self.assertTrue(primary[primary.observed.gt(0)].index.equals(restricted.index))
        for cohort, frame in [('primary',primary), ('sensitivity',restricted),
                              ('primary_on_positive',primary.loc[restricted.index])]:
            self.assertEqual(list(self.scores.loc[cohort].index), LABELS)
            for label in LABELS:
                row = self.scores.loc[(cohort,label)]
                diff = (frame[label]-frame.observed).to_numpy()
                self.assertEqual(row.n,len(diff))
                self.assertAlmostEqual(row.mae,np.mean(np.abs(diff)))
                self.assertAlmostEqual(row.rmse,np.linalg.norm(diff)/np.sqrt(len(diff)))
                self.assertAlmostEqual(row.bias,diff.mean())
                self.assertEqual(row.over_ten,(np.abs(diff)>10).sum())
                self.assertEqual(row.within_one,(np.abs(diff)<=1).sum())
        misses = primary[(primary.SVR_B_extended-primary.observed).abs().gt(10)]
        self.assertEqual(len(misses),92)
        self.assertEqual(misses.observed.eq(0).sum(),83)
        self.assertTrue(misses[misses.observed.gt(0)].program.eq(171).all())
        self.assertTrue(primary[primary.SVR_B_extended.lt(0)].program.eq(171).all())

    def test_partitions_of_error_reconcile(self):
        contrib = pd.read_csv(TABLES/'test_contributions.csv')
        scores = self.scores.loc['primary']
        for (a,b), rows in contrib.groupby(['reference','comparison']):
            self.assertEqual(rows.n.sum(),885)
            for metric in ('mae','rmse'):
                self.assertAlmostEqual(rows[metric+'_gain'].sum(),scores.at[a,metric]-scores.at[b,metric])
        groups = pd.read_csv(TABLES/'test_groups.csv').query("cohort == 'primary'")
        for label in CORE:
            for grouping, rows in groups[groups.model.eq(label)].groupby('group'):
                self.assertEqual(len(rows),17 if grouping=='program' else 2)
                self.assertEqual(rows.n.sum(),885)
                self.assertAlmostEqual(rows.sq_share.sum(),1)
                self.assertAlmostEqual(rows.abs_share.sum(),1)
                self.assertAlmostEqual(np.average(rows.mae,weights=rows.n),scores.at[label,'mae'])
                self.assertAlmostEqual(np.average(rows.rmse**2,weights=rows.n),scores.at[label,'rmse']**2)

    def test_program_breakdown_and_paired_signs(self):
        rows = pd.read_csv(TABLES/'test_program_outcomes.csv')
        scores = self.scores.loc['primary']
        for model in CORE:
            x = rows.loc[rows.model.eq(model)]
            self.assertEqual(x.n.sum(),885)
            self.assertAlmostEqual(np.average(x.bias,weights=x.n), scores.at[model,'bias'])
            self.assertAlmostEqual(np.average(x.mae,weights=x.n), scores.at[model,'mae'])
            self.assertEqual(x.over_ten.sum(), scores.at[model,'over_ten'])
        for r in pd.read_csv(TABLES/'test_paired.csv').itertuples():
            a,b = self.scores.loc[(r.cohort,r.reference)], self.scores.loc[(r.cohort,r.comparison)]
            self.assertAlmostEqual(r.delta_mae,a.mae-b.mae)
            self.assertEqual(r.closer_reference+r.closer_comparison+r.ties, r.n)
            self.assertLessEqual(r.lower95,r.upper95)

    def test_stratified_paired_sampling(self):
        d = pd.DataFrame({'a':[1.,1.,7.], 'b':[-2.,-2.,-8.]})
        group = pd.Series([10,10,20])
        # Constant values within a program imply zero variation under stratification.
        np.testing.assert_allclose(paired_bootstrap(d,group,draws=251),[[3,-4],[3,-4]])
        with self.assertRaisesRegex(ValueError,'Unpaired rows'):
            paired_bootstrap(d,group.iloc[::-1],draws=3)


if __name__ == '__main__':
    unittest.main()
