import copy
import unittest
from scripts.fixed_evidence_strength_gate import assess_strength


def metrics():
    rows=[]
    for family in ('BTC','AULF'):
        for seed in (17,29,43):
            for arm,mae in [('FULL',9.5),('ORDINARY_ESM',10.),('NUMERIC_STRONG',10.2)]:
                rows.append(dict(family=family,seed=seed,arm=arm,mae=mae,pinball=mae,
                                 early_mae=mae,late_mae=mae))
    return {'split':'TUNE','rows':rows}


class StrengthGateTest(unittest.TestCase):
    def test_consistent_gain_passes(self):
        result=assess_strength(metrics())
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['gain_vs_ordinary'],.05)

    def test_test_split_or_missing_seed_cannot_open_gate(self):
        m=metrics();m['split']='FINAL_TEST'
        with self.assertRaisesRegex(ValueError,'TUNE'):assess_strength(m)
        m=metrics();m['rows'].pop()
        with self.assertRaisesRegex(ValueError,'complete'):assess_strength(m)

    def test_duplicate_nonfinite_or_zero_reference_rejected(self):
        for mode in ('duplicate','nonfinite','zero'):
            m=metrics()
            if mode=='duplicate':m['rows'].append(copy.deepcopy(m['rows'][0]))
            elif mode=='nonfinite':m['rows'][0]['mae']=float('nan')
            else:m['rows'][1]['mae']=0.
            with self.assertRaises(ValueError):assess_strength(m)

    def test_one_family_regression_cannot_hide_in_macro_gain(self):
        m=metrics()
        for r in m['rows']:
            if r['arm']=='FULL':r['mae']=10.3 if r['family']=='BTC' else 8.
        self.assertFalse(assess_strength(m)['passed'])
        self.assertIn('family_regression',assess_strength(m)['failures'])

    def test_bad_late_period_and_interval_quality_fail(self):
        m=metrics()
        for r in m['rows']:
            if r['arm']=='FULL':r['late_mae']=11.;r['pinball']=11.
        result=assess_strength(m)
        self.assertFalse(result['passed'])
        self.assertIn('time_block_regression',result['failures'])
        self.assertIn('pinball_regression',result['failures'])

    def test_one_lucky_seed_does_not_pass(self):
        m=metrics()
        for r in m['rows']:
            if r['arm']=='FULL':r['mae']=6. if r['seed']==17 else 10.1
        self.assertIn('fewer_than_two_seed_wins',assess_strength(m)['failures'])

    def test_time_blocks_pool_families_as_precommitted(self):
        m=metrics()
        for r in m['rows']:
            if r['arm']=='FULL':r['early_mae']=10.3 if r['family']=='BTC' else 8.
        self.assertTrue(assess_strength(m)['passed'])


if __name__=='__main__':unittest.main()
