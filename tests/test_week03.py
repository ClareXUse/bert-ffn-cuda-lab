import copy
import math
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from coursework.week03.graph_pass import fuse_graph
from coursework.week03.precision import decode, encode, precision_rows, zero_small
from coursework.week03.run import json_data, manifest, produce, verify


class GraphPassTest(unittest.TestCase):
    def test_nonadjacent_pairs_keep_topology_and_reach_fixed_point(self):
        graph = {"id": "nonadjacent", "outputs": ["y", "q"],
                 "nodes": [["t", "Add", "x", "b"], ["q", "Relu", "x"], ["y", "Relu", "t"]]}
        original = copy.deepcopy(graph)
        rewritten, receipt = fuse_graph(graph)
        self.assertEqual(rewritten["nodes"], [["q", "Relu", "x"], ["y", "BiasRelu", "x", "b"]])
        self.assertEqual(rewritten["outputs"], graph["outputs"])
        self.assertEqual(receipt["fusions"], 1)
        self.assertEqual(graph, original)
        self.assertEqual(fuse_graph(rewritten)[0], rewritten)

    def test_two_relu_users_share_the_add(self):
        graph = {"id": "shared", "outputs": ["y", "z"],
                 "nodes": [["t", "Add", "x", "b"], ["y", "Relu", "t"], ["z", "Relu", "t"]]}
        rewritten, receipt = fuse_graph(graph)
        self.assertEqual(rewritten, graph)
        self.assertEqual([event["reason"] for event in receipt["decisions"]], ["shared_intermediate"] * 2)

    def test_disallows_forward_reference(self):
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            fuse_graph({"id": "bad", "outputs": ["y"], "nodes": [["y", "Relu", "z"]]})


class PrecisionTest(unittest.TestCase):
    def test_all_bytes_round_trip_including_signed_zero(self):
        for bits in range(256):
            value = decode(bits)
            if bits in (127, 255):
                self.assertTrue(math.isnan(value))
            else:
                self.assertTrue(math.isfinite(value))
            self.assertEqual(encode(value), bits)
        self.assertEqual(math.copysign(1, decode(128)), -1)

    def test_midpoints_choose_even_codes_on_both_signs(self):
        for low in range(126):
            midpoint = (decode(low) + decode(low + 1)) / 2
            even = low + low % 2
            self.assertEqual(encode(midpoint), even)
            self.assertEqual(encode(-midpoint), even | 128)
        self.assertEqual(decode(encode(-512)), -448)

    def test_zero_rule_applies_to_decoded_value_in_combination(self):
        self.assertEqual(zero_small(-0.25), -0.25)
        self.assertEqual(zero_small(0.245), 0.0)
        self.assertEqual(zero_small(decode(encode(0.245))), 0.25)
        rows = list(precision_rows("tiny", 1, 1))
        self.assertEqual([row["output_zeros"] for row in rows], [1, 1, 1, 1])

    def test_artifacts_are_recomputed_and_tampering_is_detected(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            artifacts = produce()
            for name, content in artifacts.items():
                (folder / name).write_bytes(content)
            (folder / "artifact-manifest.json").write_bytes(json_data(manifest(artifacts)))
            verify(folder)
            with (folder / "precision.csv").open("ab") as output:
                output.write(b"\n")
            with self.assertRaisesRegex(ValueError, "precision.csv"):
                verify(folder)
