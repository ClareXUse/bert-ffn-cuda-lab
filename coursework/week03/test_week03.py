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


if __name__=='__main__':unittest.main(verbosity=2)
