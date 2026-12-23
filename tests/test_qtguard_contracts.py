"""Synthetic inputs only. No patient data, external calls or model required by the tests."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qtguard_core.guardrails import build_safe_output
from qtguard_core.rag_pipeline import _is_evidence_weak, run_qtguard_with_retrieval
from qtguard_core.schema import QTGuardOutput


class RetrievalTests(unittest.TestCase):
    """Exercise the score and margin rules independently of the retriever."""

    def check_weak(self, scores, expected):
        evidence = [SimpleNamespace(score=x) for x in scores]
        weak, top, margin = _is_evidence_weak(
            evidence, score_threshold=0.125, margin_threshold=0.25
        )
        self.assertEqual(weak, expected, f"Unexpected gate decision for {scores}")
        if scores:
            self.assertEqual(top, scores[0])
        if len(scores) > 1:
            self.assertAlmostEqual(margin, scores[0] - scores[1])

    def test_no_evidence_is_weak(self):
        self.check_weak([], True)

    def test_low_score_is_weak_despite_large_margin(self):
        self.check_weak([0.0625, -1.0], True)

    def test_borderline_near_tie_is_weak(self):
        self.check_weak([0.375, 0.3125], True)

    def test_borderline_clear_winner_passes(self):
        self.check_weak([0.375, 0.0], False)

    def test_exact_margin_is_accepted(self):
        self.check_weak([0.375, 0.125], False)

    def test_exact_score_floor_with_clear_margin_passes(self):
        self.check_weak([0.125, -0.25], False)

    def test_high_score_boundary_ignores_margin(self):
        self.check_weak([0.5, 0.5], False)


class OutputTests(unittest.TestCase):
    """Only replace the MedGemma boundary. Exercise real guards and schemas."""

    complete = "QTc=520 ms; K=3.1; Mg=1.6; Meds: ondansetron"

    def setUp(self):
        self.generate = Mock()
        module = SimpleNamespace(generate_qtguard_output=self.generate)
        modules = patch.dict("sys.modules", {"qtguard_core.inference": module})
        modules.start()
        self.addCleanup(modules.stop)

    def check_output(self, chart):
        result = build_safe_output(chart)
        self.assertIsInstance(result, QTGuardOutput)
        json.dumps(result.model_dump(), allow_nan=False)
        return result

    def test_measurements_produce_structured_output(self):
        self.generate.return_value = QTGuardOutput(
            risk_summary="Synthetic result", action_plan=["Example"],
            patient_counseling="Example", audit_view={},
        )
        result = self.check_output(self.complete)
        self.generate.assert_called_once_with(self.complete)
        self.assertEqual(result.risk_summary, "Synthetic result")
        self.assertEqual(result.audit_view.missing_data, [])

    def test_missing_measurements_produce_structured_output(self):
        result = self.check_output("Meds: ondansetron only")
        self.generate.assert_not_called()
        self.assertCountEqual(
            result.audit_view.missing_data, ["QTc", "Potassium (K)", "Magnesium (Mg)"]
        )

    def test_pending_inputs_prevent_inference(self):
        for token in ("pending", "unknown", "N/A", "null"):
            with self.subTest(token=token):
                result = self.check_output(f"QTc={token}; K=3.1; Mg=1.6")
                self.generate.assert_not_called()
                self.assertEqual(result.audit_view.missing_data, ["QTc"])

    def test_model_failure_is_visible_in_audit(self):
        self.generate.side_effect = RuntimeError("offline test")
        result = self.check_output(self.complete)
        self.generate.assert_called_once_with(self.complete)
        self.assertIn("inference failed", result.risk_summary.lower())
        self.assertTrue(any("RuntimeError" in n for n in result.audit_view.notes))

    @patch("qtguard_core.rag_pipeline.get_retriever")
    def test_final_deferral_decisions_without_retrieval(self, get_retriever):
        # Check only the final deferral flag, not retrieval quality or model accuracy.
        get_retriever.return_value.search.return_value = []
        self.generate.side_effect = RuntimeError("offline test")
        path = Path(__file__).resolve().parents[1] / "assets" / "eval_cases.jsonl"
        cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        self.assertGreaterEqual(len(cases), 20)
        for case in cases:
            with self.subTest(case=case["case_id"]):
                _, _, deferred = run_qtguard_with_retrieval(case["mini_chart"])
                self.assertIs(deferred, case["expect_deferral"])


if __name__ == "__main__":
    unittest.main()
