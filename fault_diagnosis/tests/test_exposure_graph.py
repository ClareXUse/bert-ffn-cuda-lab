import unittest
from fault_diagnosis.exposure_graph import exposure_graph


def row(key, text):
    return dict(id=key, body=text, target_text='')


class ExposureTests(unittest.TestCase):
    def test_excluded_bridge_propagates_old_test_exposure(self):
        rows=[row('a/b#1','first https://github.com/a/b/issues/2'),
              row('a/b#2','excluded https://github.com/a/b/issues/3'),row('a/b#3','new')]
        result=exposure_graph(rows,extra_exposed=['a/b#1'])
        self.assertEqual(result['a/b#3']['status'],'quarantined')

    def test_prior_development_family_cannot_be_fresh_calibration(self):
        rows=[row('a/b#1','old'),row('a/b#2','new'),row('a/b#3','https://github.com/a/b/issues/2')]
        prior=[[dict(id='a/b#1',group='g',split='dev'),dict(id='a/b#2',group='g',split='dev')]]
        self.assertEqual(exposure_graph(rows,prior)['a/b#3']['status'],'development_only')

    def test_short_commit_and_old_snapshot_links_survive(self):
        sha='abcdef1'+'2'*33
        rows=[row('a/b#1','https://github.com/a/b/commit/abcdef1'),
              row('a/b#1','updated text without link'),row('a/b#2','https://github.com/a/b/commit/'+sha)]
        result=exposure_graph(rows,extra_exposed=['a/b#1'])
        self.assertEqual(result['a/b#2']['status'],'quarantined')
        self.assertEqual(len(result['a/b#1']['family_members']),2)

    def test_missing_old_cases_fail_closed(self):
        prior=[[dict(id='a/b#9',group='g',split='test')]]
        with self.assertRaises(ValueError):exposure_graph([row('a/b#1','new')],prior)

    def test_aliases_and_comments_are_not_dropped(self):
        rows=[row('Microsoft/DeepSpeed#1','first'),
              dict(row('a/b#2','second'),comments=[dict(body='https://github.com/microsoft/DeepSpeed/issues/1')]),
              row('deepspeedai/deepspeed#1','new snapshot')]
        result=exposure_graph(rows,extra_exposed=['Microsoft/DeepSpeed#1'])
        self.assertEqual(len(result),2)
        self.assertEqual(result['a/b#2']['status'],'quarantined')

    def test_unrecognized_prior_split_fails_closed(self):
        prior=[[dict(id='a/b#1',group='g',split='test_typo')]]
        with self.assertRaises(ValueError):exposure_graph([row('a/b#1','new')],prior)


if __name__=='__main__':unittest.main()
