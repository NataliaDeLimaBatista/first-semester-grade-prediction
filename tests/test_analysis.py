"""Regression checks for the frozen public release and all out-of-fold forecasts."""
import unittest
import numpy as np
import pandas as pd
from src.audit import A, AGE, C, M, P, Q, Y, ROOT, load_release, freeze, screen, validate
from src.baselines import MODELS, MAIN, cross_validate, influence, make_features


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.info, cls.dictionary, cls.checks = load_release()
        cls.ids = freeze(cls.x)
        cls.z = cls.x.loc[cls.ids.gt(0), MODELS[MAIN]+[Y]]
        cls.cv = cls.ids.loc[cls.z.index]
        cls.out, cls.details, cls.summary = cross_validate(cls.z, cls.cv)

    def test_release(self):
        self.assertEqual(self.x.shape, (4424,37))
        self.assertEqual(self.dictionary.field.nunique(), 37)
        self.assertEqual(self.info['grade_zero_and_no_approved'], 718)
        self.assertEqual(self.info['grade_positive'], 3706)
        self.assertEqual(self.checks.sum(), 0)
        self.assertEqual((self.dictionary.role == 'enrollment predictor').sum(), 6)
        self.assertEqual((self.dictionary.role == 'response').sum(), 1)
        self.assertEqual(len(self.checks), 33)

    def test_checks_detect_bad_values(self):
        bad = self.x.head(3).copy()
        bad.loc[0, C] = -1
        bad.loc[1, Y] = 21
        bad.loc[2, AGE] = -2
        self.assertEqual(validate(bad).sum(), 3)

    def test_holdout_is_disjoint(self):
        self.assertEqual(self.ids.value_counts().sort_index().tolist(), [885,708,708,708,708,707])
        self.assertTrue(self.out.index.equals(self.z.index))
        self.assertFalse(self.out.index.isin(self.ids[self.ids==0].index).any())
        self.assertEqual(self.z[C].nunique(), 17)
        self.assertTrue((pd.crosstab(self.x[C], self.ids)>0).all().all())
        with self.assertRaises(ValueError):
            cross_validate(self.x, self.ids)

    def test_feature_guard_and_scaling(self):
        for bad in ['Target',Y,'Curricular units 1st sem (approved)','Debtor','row_id']:
            with self.assertRaises(ValueError):
                make_features([C, bad])
        fit = self.z.loc[self.cv!=1]
        encoder = make_features(MODELS[MAIN]).fit(fit[MODELS[MAIN]])
        np.testing.assert_allclose(encoder.named_transformers_['numeric'].mean_,
                                   fit[[A,P,AGE]].mean().to_numpy())

    def test_flags_are_descriptive(self):
        summary, flags = screen(self.z)
        age = summary.set_index('field').loc[AGE]
        self.assertEqual((age.lower, age.upper, age.above), (10,34,346))
        self.assertEqual(len(self.z), len(self.out))
        self.assertTrue(flags.row_id.isin(self.z.index).all())
        self.assertEqual(flags[flags.field.isin([A,P,AGE])].row_id.nunique(),443)
        self.assertEqual(self.z[Y].eq(0).sum(), 594)

    def test_independent_predictions(self):
        # Independent linear algebra on the unscaled features. Build the indicator
        # columns only from each fit subset. New codes produce a row of zeros.
        for k in range(1,6):
            train, val = self.z.loc[self.cv!=k], self.z.loc[self.cv==k]
            np.testing.assert_allclose(self.out.loc[val.index,'Median'],train[Y].median())
            for label, fields in MODELS.items():
                if not fields:
                    continue
                def independent(block):
                    design = [np.ones(len(block))]
                    for col in fields:
                        if col in [C,Q,M]:
                            for level in sorted(train[col].unique())[1:]:
                                design.append((block[col]==level).astype(float))
                        else:
                            design.append(block[col])
                    return np.column_stack(design)
                X = independent(train)
                coeff = np.linalg.lstsq(X,train[Y].values,rcond=None)[0]
                np.testing.assert_allclose(independent(val)@coeff,
                                           self.out.loc[val.index,label],atol=1e-7)

    def test_metrics(self):
        expected = [3.00026,2.89529,2.80595,2.81936]
        np.testing.assert_allclose(self.summary.mean_mae, expected, atol=1e-5)
        for row in self.details.itertuples():
            oo = self.out[self.out.fold == row.fold]
            error = oo.observed - oo[row.model]
            self.assertAlmostEqual(error.abs().mean(),row.mae)
            self.assertAlmostEqual(np.sqrt(error.pow(2).mean()),row.rmse)
        self.assertEqual((self.out[MAIN]<0).sum(),15)

    def test_influence(self):
        diag, _, stats = influence(self.z)
        self.assertAlmostEqual(diag.leverage.sum(),stats['rank'])
        self.assertTrue(diag.unit_leverage.equals(diag.cooks_d.isna()))
        self.assertEqual(stats['unit_leverage'], 5)
        unique = (self.z[M].map(self.z[M].value_counts())==1) | (self.z[Q].map(self.z[Q].value_counts())==1)
        self.assertTrue(unique.equals(diag.unit_leverage))
        self.assertEqual(stats['review_cook'],228)


if __name__=='__main__':
    unittest.main()
