"""Independent exact-value checks plus graph legality/visibility regressions."""
import copy
import importlib.util
import json
import math
import unittest
from fractions import Fraction
from pathlib import Path
from fp8 import decode, encode, quantize
from graph_pass import rewrite
from precision import transform

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('original_lab',ROOT/'工具/lab.py')
lab=importlib.util.module_from_spec(spec);spec.loader.exec_module(lab)


def exact(byte):
    sign=-1 if byte & 128 else 1
    e,m=(byte>>3)&15,byte&7
    if e==15 and m==7:return None
    return sign*(Fraction(m,512) if e==0 else (1+Fraction(m,8))*Fraction(2)**(e-7))


class FP8Tests(unittest.TestCase):
    def test_all_finite_codes_round_trip_and_independent_decode(self):
        for b in range(256):
            ref=exact(b)
            if ref is None:self.assertTrue(math.isnan(decode(b)));continue
            self.assertEqual(Fraction(decode(b)),ref)
            self.assertEqual(encode(decode(b)),b)

    def test_all_adjacent_midpoints_and_both_sides(self):
        for b in range(126):
            midpoint=float((exact(b)+exact(b+1))/2)
            expected=b if b%2==0 else b+1
            for sign,bit in [(1,0),(-1,128)]:
                self.assertEqual(encode(sign*midpoint),expected|bit)
                self.assertEqual(encode(sign*math.nextafter(midpoint,0)),b|bit)
                self.assertEqual(encode(sign*math.nextafter(midpoint,math.inf)),(b+1)|bit)

    def test_specials_saturation_and_signed_zero(self):
        self.assertEqual(encode(-0.0),128)
        self.assertEqual(math.copysign(1,decode(128)),-1)
        self.assertTrue(math.isnan(decode(encode(math.nan))))
        for v in [448,449,512,1e20,math.inf]:
            self.assertEqual(quantize(v),448)
            self.assertEqual(quantize(-v),-448)

    def test_boundary_table(self):
        import csv
        records=csv.DictReader((ROOT/'核对基准/边界.csv').read_text(encoding='utf-8-sig').splitlines())
        for r in records:
            if r['kind']=='e4m3fn_byte_hex':
                actual=decode(int(r['input'],16))
                if r['expected']=='NaN':self.assertTrue(math.isnan(actual))
                else:self.assertEqual(actual,float(r['expected']))
            elif r['kind'] in {'fp8_round_even','fp8_saturate'}:
                self.assertEqual(quantize(float(r['input'])),float(r['expected']))

    def test_threshold_is_strict_and_after_quantization(self):
        self.assertEqual(transform(.25,'threshold'),.25)
        self.assertEqual(transform(-.25,'threshold'),-.25)
        self.assertEqual(transform(.234375,'threshold'),0)
        self.assertEqual(transform(.246,'fp8_then_threshold'),.25)
        self.assertEqual(transform(.246,'threshold'),0)


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.graphs=json.loads((ROOT/'输入/图样例.json').read_text(encoding='utf-8'))

    def test_original_graphs_all_visible_outputs_and_immutable(self):
        before=copy.deepcopy(self.graphs)
        for g,count in zip(self.graphs,[1,0,0,0]):
            result,audit=rewrite(g)
            self.assertEqual(audit['fusions'],count)
            self.assertEqual(result['outputs'],g['outputs'])
            for shift in [-17,0,11]:
                x=[((i*7+shift)%31-15)/8 for i in range(18)]
                self.assertEqual(lab.evaluate(g,x,[-.25,0,.5]),lab.evaluate(result,x,[-.25,0,.5]))
            second,again=rewrite(result)
            self.assertEqual(second,result);self.assertEqual(again['fusions'],0)
        self.assertEqual(before,self.graphs)

    def test_nonadjacent_legal_keeps_unrelated_node(self):
        g={'id':'extra','outputs':['y','u'],'nodes':[['t','Add','x','b'],['u','Relu','x'],['y','Relu','t']]}
        r,a=rewrite(g)
        self.assertEqual(a['fusions'],1)
        self.assertEqual(r['nodes'],[['u','Relu','x'],['y','BiasRelu','x','b']])

    def test_duplicate_output_or_bad_topology_rejected(self):
        for nodes in [[['t','Relu','missing']],[['t','Relu','x'],['t','Relu','x']]]:
            with self.assertRaises(ValueError):rewrite({'id':'bad','outputs':['t'],'nodes':nodes})

    def test_visible_add_and_branches_not_deleted(self):
        for g in self.graphs[1:]:self.assertEqual(rewrite(g)[0],g)

    def test_repeated_argument_counts_as_two_uses(self):
        g={'id':'twice','outputs':['y'],'nodes':[
            ['t','Add','x','b'],['u','Add','t','t'],['y','Relu','u']]}
        r,a=rewrite(g)
        self.assertEqual(r,g)
        self.assertEqual(a['decisions'][0]['reason'],'consumer_count_not_one')

    def test_result_mutation_does_not_change_original(self):
        for graph in self.graphs:
            g=copy.deepcopy(graph);g['metadata']={'labels':['before']}
            before=copy.deepcopy(g);result,_=rewrite(g)
            for source in g['nodes']:
                self.assertTrue(all(node is not source for node in result['nodes']))
            result['nodes'][0][2]='changed_in_result'
            result['outputs'].append('result_only')
            result['metadata']['labels'].append('result_only')
            self.assertEqual(g,before)

    def test_original_mutation_does_not_change_result(self):
        for graph in self.graphs:
            g=copy.deepcopy(graph);g['metadata']={'labels':['before']}
            result,_=rewrite(g);before=copy.deepcopy(result)
            g['nodes'][-1][2]='changed_in_source'
            g['outputs'].append('source_only')
            g['metadata']['labels'].append('source_only')
            self.assertEqual(result,before)

    def test_many_outputs_and_mixed_visibility(self):
        nodes=[]; outputs=[]
        for i in range(200):
            nodes.extend([[f't{i}','Add','x','b'],[f'y{i}','Relu',f't{i}']])
            outputs.append(f'y{i}')
            if i%2==0:outputs.append(f't{i}')
        g={'id':'mixed','nodes':nodes,'outputs':outputs}
        r,a=rewrite(g)
        self.assertEqual(a['fusions'],100)
        self.assertEqual(r['outputs'],outputs)
        self.assertEqual(lab.evaluate(g,[.125,-.25,.5],[.25]),
                         lab.evaluate(r,[.125,-.25,.5],[.25]))
        self.assertEqual(rewrite(r)[1]['fusions'],0)

    def test_source_node_visits_have_linear_bound(self):
        # Count node visits instead of asserting noisy wall-clock timings.
        class VisitedNodes(list):
            def __init__(self, values):
                super().__init__(values);self.visits=0
            def __iter__(self):
                for n in super().__iter__():
                    self.visits+=1;yield n
            def __deepcopy__(self,memo):
                return [copy.deepcopy(n,memo) for n in self]
        for pairs in [64,256,1024]:
            nodes=VisitedNodes([node for i in range(pairs) for node in
                [[f't{i}','Add','x','b'],[f'y{i}','Relu',f't{i}']]])
            r,a=rewrite({'id':'scale','nodes':nodes,'outputs':[f'y{i}' for i in range(pairs)]})
            self.assertEqual(a['fusions'],pairs)
            self.assertLessEqual(nodes.visits,6*len(nodes))
            self.assertEqual(len(r['nodes']),pairs)

    def test_empty_missing_consumer_and_wrong_consumer(self):
        for nodes,outputs,reason in [
            ([['t','Add','x','b']],['x'],'consumer_count_not_one'),
            ([['t','Add','x','b'],['u','Add','t','b']],['u'],'sole_consumer_not_Relu')]:
            g={'id':'unfused','nodes':nodes,'outputs':outputs}
            r,a=rewrite(g)
            self.assertEqual(r,g);self.assertEqual(a['decisions'][0]['reason'],reason)
        empty={'id':'empty','nodes':[],'outputs':['x']}
        self.assertEqual(rewrite(empty)[0],empty)


if __name__=='__main__':unittest.main(verbosity=2)
