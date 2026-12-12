import copy
import unittest
from fault_diagnosis.data_audit import digest
from fault_diagnosis.exposure_graph import exposure_graph
from fault_diagnosis.relation_review import validated_merges


class RelationTests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id='a/b#1',body='first problem'),dict(id='a/b#2',body='second problem')]
        self.scan=dict(pairs=[dict(a='a/b#1',b='a/b#2',score=.1)])
        self.review=dict(pair_decisions_complete=True,training_approved=False,
            pairs=[dict(a='a/b#1',b='a/b#2',decision='merge_for_isolation',finding='Shared device proxy',
            views=[dict(id=r['id'],start=0,end=len(r['body']),body_sha256=digest(r['body'].encode()),view_sha256=digest(r['body'].encode())) for r in self.rows])],
            hardware_groups=[],manual_merge_pairs=[['a/b#1','a/b#2']],
            bound_inputs={r['id']:digest(r['body'].encode()) for r in self.rows})

    def test_conservative_relation_propagates_exposure(self):
        edges=validated_merges(self.review,self.rows,self.scan)
        graph=exposure_graph(self.rows,manual_merge_pairs=edges,extra_exposed=['a/b#1'])
        self.assertEqual(graph['a/b#2']['status'],'quarantined')

    def test_incomplete_or_stale_review_cannot_supply_edges(self):
        changed=copy.deepcopy(self.review);changed['pairs']=[]
        with self.assertRaises(ValueError):validated_merges(changed,self.rows,self.scan)
        changed=copy.deepcopy(self.review);changed['pairs'][0]['views'][0]['end']-=1
        with self.assertRaises(ValueError):validated_merges(changed,self.rows,self.scan)
        changed=copy.deepcopy(self.rows);changed[0]['body']='changed after review'
        with self.assertRaises(ValueError):validated_merges(self.review,changed,self.scan)

    def test_nonmerge_never_splits_old_group_and_unjustified_edge_is_rejected(self):
        changed=copy.deepcopy(self.review)
        changed['pairs'][0]['decision']='no_additional_merge'
        with self.assertRaises(ValueError):validated_merges(changed,self.rows,self.scan)
        changed['manual_merge_pairs']=[]
        edges=validated_merges(changed,self.rows,self.scan)
        prior=[[dict(id=r['id'],group='old',split='test') for r in self.rows]]
        graph=exposure_graph(self.rows,prior,manual_merge_pairs=edges)
        self.assertEqual(graph['a/b#1']['group'],graph['a/b#2']['group'])


if __name__=='__main__':unittest.main()
