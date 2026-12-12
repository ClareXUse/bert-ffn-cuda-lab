import unittest
from fault_diagnosis.selective_metrics import risk_coverage,operating_point,rejection_metrics,calibrate_fixed_grid


def row(i,score,correct,**extra):return dict(id=str(i),score=score,correct=correct,**extra)


class SelectiveMetricsTests(unittest.TestCase):
    def test_ties_are_indivisible_and_order_invariant(self):
        rows=[row(1,.9,True),row(2,.9,False),row(3,.1,True)]
        a=risk_coverage(rows);b=risk_coverage(list(reversed(rows)))
        self.assertEqual(a,b)
        self.assertEqual([p['accepted'] for p in a['attainable_threshold_points']],[0,2,3])
        self.assertAlmostEqual(a['aurc_candidate_normalized'],(0.5+0.5+1/3)/3)

    def test_reject_all_is_not_zero_risk_success(self):
        rows=[row(1,.1,False)]
        point=operating_point(rows,.2)
        self.assertIsNone(point['selective_risk']);self.assertEqual(point['coverage'],0)
        result=risk_coverage([row(1,.9,False,eligible=False)])
        self.assertIsNone(result['aurc_candidate_normalized'])
        self.assertEqual(result['maximum_coverage'],0)

    def test_native_abstentions_remain_in_coverage_denominator(self):
        result=risk_coverage([row(1,.8,True),row(2,.9,False,eligible=False)])
        self.assertEqual(result['maximum_coverage'],.5)
        self.assertEqual(result['attainable_threshold_points'][-1]['selective_risk'],0)

    def test_false_rejection_of_known_cases_is_visible(self):
        result=rejection_metrics([dict(should_abstain=True,abstained=True),
                                  dict(should_abstain=False,abstained=True),
                                  dict(should_abstain=False,abstained=False)])
        self.assertEqual(result['abstention_precision'],.5)
        self.assertEqual(result['abstention_recall'],1)
        self.assertEqual(result['known_false_rejection_rate'],.5)

    def test_tiny_perfect_calibration_cannot_claim_low_risk(self):
        rows=[row(i,.9,True,group=str(i),split='calibration') for i in range(8)]
        result=calibrate_fixed_grid(rows,[.5],target_risk=.1)
        self.assertIsNone(result['selected'])
        self.assertGreater(result['points'][0]['risk_upper'],.3)
        rows=[row(i,.9,True,group=str(i),split='calibration') for i in range(40)]
        result=calibrate_fixed_grid(rows,[.5],target_risk=.1)
        self.assertEqual(result['selected']['accepted'],40)

    def test_repeated_family_and_test_labels_cannot_calibrate(self):
        rows=[row(i,.9,True,group='same',split='calibration') for i in range(2)]
        with self.assertRaisesRegex(ValueError,'independent group'):calibrate_fixed_grid(rows,[.5])
        rows=[row(1,.9,True,group='g',split='test')]
        with self.assertRaisesRegex(ValueError,'calibration records'):calibrate_fixed_grid(rows,[.5])

    def test_nonfinite_and_duplicate_rows_are_rejected(self):
        with self.assertRaises(ValueError):risk_coverage([row(1,float('nan'),True)])
        with self.assertRaises(ValueError):risk_coverage([row(1,.1,True),row(1,.2,False)])


if __name__=='__main__':unittest.main()
