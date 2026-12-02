from copy import deepcopy
import json
from pathlib import Path
import unittest

from agent.claim_verification import CONTROLLED, LEGACY, GRAPH_DOC, ProposedAnswer, VerifyClaims, compact_receipt
from agent.evidence import WALL_SAMPLE_TIMER, WALL_TIMING_PROTOCOLS
from agent.review_cases import CaseLibrary, Revision

ROOT = Path(__file__).resolve().parents[1]


def verify(claim, evidence, trace, **scope):
    proposal = ProposedAnswer.model_validate({"status": "answered", "claims": [claim]})
    return VerifyClaims(evidence, trace, **scope).review(proposal)


def trace_evidence(trace):
    return {key: ref for event in trace if event["event"] == "tool"
            for key, ref in zip(event.get("reference_ids", []), event["result"]["sources"])}


class ClaimTests(unittest.TestCase):
    def test_wall_clock_requires_registered_boundary_and_its_own_values(self):
        live = json.loads((ROOT / "p34-evidence/qwen-p95.json").read_bytes())
        trace = live["trace"]
        data = next(row for row in trace if row.get("name") == "compare_runs")["result"]["data"]
        wall = {**live["answer"]["claims"][0]["claim"], "basis": "synchronized_wall"}
        for side, values in (("baseline", (4, 5, 6)), ("treatment", (2, 3, 4))):
            for row, value in zip(data[side]["processes"], values, strict=True):
                row["wall_p95_ms"] = value
        evidence = trace_evidence(trace)
        self.assertEqual(verify(wall, evidence, trace)[1][0]["code"], "timing_basis_unavailable")
        data["condition"]["wall_timing"] = WALL_SAMPLE_TIMER
        data["condition"]["wall_script_sha256"] = WALL_TIMING_PROTOCOLS["p00-controlled-v1"][1]
        checked, issues = verify(wall, evidence, trace)
        self.assertEqual(issues, [])
        self.assertEqual([(item["basis"], item["display"]) for item in checked[0]["measurements"]],
                         [("synchronized_wall", value) for value in ("5.0000", "3.0000", "-40.0000")])
        relative = checked[0]["measurements"][-1]
        self.assertEqual(verify({**relative, "denominator_ms": "3.9793"}, evidence, trace)[1][0]["code"],
                         "denominator_conflict")
        data["baseline"]["processes"][0].pop("wall_p95_ms")
        self.assertEqual(verify(wall, evidence, trace)[1][0]["code"], "timing_percentile_unavailable")
        data["condition"]["source_commit"] = "0" * 40
        self.assertEqual(verify(wall, evidence, trace)[1][0]["code"], "timing_basis_unavailable")

    def test_p95_is_bound_to_all_registered_processes_and_its_own_denominator(self):
        live = json.loads((ROOT / "p33-evidence/qwen.json").read_bytes())
        trace = live["trace"]
        event = next(row for row in trace if row.get("name") == "compare_runs")
        base = live["answer"]["claims"][0]["claim"]
        tail = {**base, "percentiles": ["p95"]}
        claims, issues = verify(tail, trace_evidence(trace), trace, cohort=CONTROLLED)
        self.assertEqual(issues, [])
        measurements = {row["field"]: row for row in claims[0]["measurements"]}
        self.assertEqual(measurements["baseline_p95"]["display"], "3.9793")
        self.assertEqual(measurements["treatment_p95"]["display"], "2.1658")
        relative = measurements["relative_p95_change_percent"]
        self.assertEqual(relative["denominator_ms"], "3.9793")
        _, issues = verify({**relative, "denominator_ms": "2.7197"}, trace_evidence(trace), trace)
        self.assertEqual(issues[0]["code"], "denominator_conflict")
        process = event["result"]["data"]["baseline"]["processes"][1]
        process.pop("gpu_p95_ms")
        _, issues = verify(tail, trace_evidence(trace), trace)
        self.assertEqual(issues[0]["code"], "timing_percentile_unavailable")
        self.assertEqual(verify(base, trace_evidence(trace), trace)[1], [])

    def test_rounded_measurement_rejects_wrong_value_unit_denominator_or_cohort(self):
        trace = json.loads((ROOT / "p06-traces/p06-live-06/legacy_joint.json").read_bytes())["trace"]
        evidence = trace_evidence(trace)
        event = next(e for e in trace if e.get("name") == "compare_runs")
        event["receipt"] = "T2"
        event["result"]["data"]["condition"] = {"cohort": LEGACY, "case": "encoder-b1-s128-fp16", "warmup": 100}
        compact = compact_receipt("compare_runs", event["result"]["data"], [
            {"id": label} for label in event["reference_ids"]])
        self.assertEqual(compact["baseline"]["citation_ids"], event["reference_ids"][:3])
        self.assertEqual(compact["treatment"]["citation_ids"], event["reference_ids"][3:])
        claim = {"kind": "measurement", "receipt": "T2", "cohort": LEGACY,
                 "case": "encoder-b1-s128-fp16", "warmup": 100, "field": "relative_change_percent",
                 "unit": "%", "display": "-54.91", "denominator_ms": "2.57",
                 "citations": [event["reference_ids"][0], event["reference_ids"][3]]}
        output, issues = verify(claim, evidence, trace, cohort=LEGACY)
        self.assertEqual(issues, [])
        self.assertEqual(len(output[0]["citations"]), 6)
        mutations = [({"display": "-51.84"}, "measurement_value_conflict"),
                     ({"unit": "ms"}, "measurement_unit_conflict"),
                     ({"denominator_ms": "1.16"}, "denominator_conflict"),
                     ({"cohort": CONTROLLED}, "comparison_scope_conflict"),
                     ({"case": "ffn-b8-s512"}, "comparison_scope_conflict"),
                     ({"warmup": 10}, "comparison_scope_conflict"),
                     ({"reading": "causal_gain"}, "causal_inference_unsupported"),
                     ({"citations": ["E999"]}, "citation_unregistered")]
        for change, expected in mutations:
            with self.subTest(change=change):
                _, issues = verify({**claim, **change}, evidence, trace, cohort=LEGACY)
                self.assertEqual(issues[0]["code"], expected)
        data = event["result"]["data"]
        data["baseline"], data["treatment"] = data["treatment"], data["baseline"]
        data["denominator_ms"] = data["baseline"]["process_p50_median"]
        data["relative_change_percent"] = 100 * (data["treatment"]["process_p50_median"] - data["denominator_ms"]) / data["denominator_ms"]
        reverse = {**claim, "display": f"{data['relative_change_percent']:.4f}",
                   "denominator_ms": f"{data['denominator_ms']:.4f}"}
        _, issues = verify(reverse, evidence, trace, cohort=LEGACY)
        self.assertEqual(issues[0]["code"], "comparison_direction_conflict")

    def test_unrelated_ddp_wrong_version_and_document_hash_fail_independently(self):
        trace = json.loads((ROOT / "p06-traces/p06-live-06/legacy_joint.json").read_bytes())["trace"]
        evidence = trace_evidence(trace)
        ddp = next(k for k, source in evidence.items() if "#use-nn-parallel" in source["url"])
        why = next(k for k, source in evidence.items() if source["url"] == GRAPH_DOC + "#why-cuda-graphs")
        claim = {"kind": "documentation", "fact": "cuda_graph_launch", "version": "2.7", "citations": [ddp, why]}
        _, issues = verify(claim, evidence, trace, docs_version="2.7")
        self.assertEqual(issues[0]["code"], "irrelevant_citation")
        claim["citations"] = [why]
        _, issues = verify(claim, evidence, trace, docs_version="2.5")
        self.assertEqual(issues[0]["code"], "document_version_conflict")
        mutated = deepcopy(trace)
        for event in mutated:
            for source in event.get("result", {}).get("sources", []):
                if source["url"] == GRAPH_DOC + "#why-cuda-graphs":
                    source["sha256"] = "a" * 64
        _, issues = verify(claim, trace_evidence(mutated), mutated, docs_version="2.7")
        self.assertEqual(issues[0]["code"], "source_hash_mismatch")

    def test_same_version_and_anchor_with_a_mutated_excerpt_is_rejected(self):
        row = json.loads((ROOT / "official-claim-proofs.json").read_bytes())[0]
        source = {"source_id": row["id"], "sha256": row["source_digest"],
                  "url": row["url"], "kind": "official_docs"}
        trace = [{"event": "tool", "name": "search_docs", "arguments": {"version": "2.7"},
                  "reference_ids": ["E1"], "result": {"status": "ok", "sources": [source],
                  "data": [{"excerpt": "cudaGraphLaunch but with changed text"}]}}]
        claim = {"kind": "documentation", "fact": "cuda_graph_launch", "version": "2.7", "citations": ["E1"]}
        _, issues = verify(claim, {"E1": source}, trace, docs_version="2.7")
        self.assertEqual(issues[0]["code"], "mechanism_evidence_missing")

    def test_summary_reconstructs_numbers_and_requires_evidence_from_both_modes(self):
        trace = json.loads((ROOT / "p06-traces/p06-live-06/legacy_joint.json").read_bytes())["trace"]
        evidence = trace_evidence(trace)
        comparison = next(event for event in trace if event.get("name") == "compare_runs")
        comparison["receipt"] = "T2"
        comparison["result"]["data"]["condition"] = {"cohort": LEGACY, "case": "encoder-b1-s128-fp16",
                                                     "warmup": 100}
        labels = comparison["reference_ids"]
        claim = {"kind": "timing_summary", "receipt": "T2", "cohort": LEGACY, "case": "encoder-b1-s128-fp16",
                 "warmup": 100, "citations": [labels[0], labels[3]]}
        output, issues = verify(claim, evidence, trace)
        self.assertEqual(issues, [])
        measurements = output[0]["measurements"]
        self.assertTrue(measurements[-1]["display"].startswith("-54.91"))
        self.assertEqual(measurements[-1]["denominator_ms"], measurements[0]["display"])
        self.assertEqual(measurements[0]["unit"], "ms")
        for patch, code in (({"citations": [labels[0]]}, "missing_comparison_citation"),
                            ({"warmup": 10}, "comparison_scope_conflict")):
            _, issues = verify({**claim, **patch}, evidence, trace)
            self.assertEqual(issues[0]["code"], code)

    def test_unknown_documentation_fact_is_rejected_after_citation_validation(self):
        row = json.loads((ROOT / "official-claim-proofs.json").read_bytes())[0]
        source = {"source_id": row["id"], "sha256": row["source_digest"], "url": row["url"], "kind": "official_docs"}
        event = {"event": "tool", "name": "search_docs", "arguments": {"version": "2.7"}, "reference_ids": ["E1"],
                 "result": {"status": "ok", "sources": [source], "data": [{"excerpt": "Plausible text"}]}}
        claim = {"kind": "documentation", "fact": "unregistered_fact", "version": "2.7", "citations": ["E1"]}
        _, issues = verify(claim, {"E1": source}, [event])
        self.assertEqual(issues[0]["code"], "unsupported_document_fact")

    def test_prior_protocol_is_not_applied_to_new_cohort(self):
        trace = json.loads((ROOT / "p06-traces/p06-live-06/controlled.json").read_bytes())["trace"]
        evidence = trace_evidence(trace)
        desired = [k for k, v in evidence.items() if
                   v["kind"] == "experiment" or v["title"] == "scripts/timing_protocol.py:measure"]
        claim = {"kind": "protocol", "fact": "controlled_sequence", "cohort": CONTROLLED, "citations": desired}
        output, issues = verify(claim, evidence, trace, cohort=CONTROLLED)
        self.assertEqual(issues, [])
        self.assertIn("100", output[0]["text"])
        _, issues = verify({**claim, "fact": "legacy_sequence"}, evidence, trace, cohort=CONTROLLED)
        self.assertEqual(issues[0]["code"], "comparison_scope_conflict")

    def test_case_revisions_are_scoped_and_revocation_removes_last_approved(self):
        store = CaseLibrary.read()
        case = store.latest["legacy-replay-warmup"]
        self.assertEqual(len(store.hints(LEGACY, "round02-legacy")), 1)
        self.assertFalse(store.hints(CONTROLLED, "round02-legacy"))
        candidate = Revision.model_validate({**case.model_dump(), "revision": 2,
                                            "review_state": "candidate", "reviewer": None, "review_record": None})
        self.assertFalse(store.append(candidate).hints(LEGACY, "round02-legacy"))
        revoked = Revision.model_validate({**case.model_dump(), "revision": 2, "review_state": "revoked"})
        updated = store.append(revoked)
        self.assertFalse(updated.hints(LEGACY, "round02-legacy"))
        self.assertEqual(updated.history[0].review_state, "approved")
