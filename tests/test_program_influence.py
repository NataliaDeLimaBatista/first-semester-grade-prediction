"""Check aggregate influence against the paired estimates and individual errors."""
import unittest

import numpy as np
import pandas as pd

from src.audit import LOCAL, TABLES
from src.program_influence import REFERENCES, SVR, program_influence


class ProgramInfluenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = pd.read_csv(TABLES/'test_groups.csv')
        cls.results = program_influence(cls.groups)

    def test_contributions_and_original_scores(self):
        paired = pd.read_csv(TABLES/'test_paired.csv')
        paired = paired[(paired.cohort=='primary') & (paired.comparison==SVR)
                        & (paired.question=='baseline')].set_index('reference')
        self.assertEqual(set(self.results.reference),set(REFERENCES))
        for ref, tab in self.results.groupby('reference'):
            self.assertEqual(tab.program.nunique(),17)
            self.assertEqual(tab.n_program.sum(),885)
            self.assertAlmostEqual(tab.share_of_net_gain.sum(),1)
            self.assertAlmostEqual(tab.contribution.sum(),paired.at[ref,'delta_mae'])
            np.testing.assert_allclose(tab.full_gain,paired.at[ref,'delta_mae'])
            np.testing.assert_allclose(tab.contribution+tab.remaining_gain*tab.n_remaining/885,
                                       tab.full_gain)
        pd.testing.assert_frame_equal(self.results,pd.read_csv(TABLES/'program_influence.csv'))

    def test_all_omissions_against_direct_errors(self):
        filepath = LOCAL/'test_primary.csv'
        if not filepath.exists():
            self.skipTest('Run python -m src.holdout to recreate local predictions')
        pred = pd.read_csv(filepath)
        for row in self.results.itertuples():
            keep = pred.loc[pred.program.ne(row.program)]
            delta = (keep[row.reference]-keep.observed).abs()-(keep[SVR]-keep.observed).abs()
            self.assertEqual(len(keep),row.n_remaining)
            self.assertAlmostEqual(row.remaining_gain,delta.mean())

    def test_mismatched_program_rejected(self):
        groups = self.groups.copy()
        groups.loc[(groups.level=='171') & (groups.model=='Median')
                   & (groups.cohort=='primary'), 'n'] -= 1
        with self.assertRaisesRegex(ValueError,'matched scores'):
            program_influence(groups)
