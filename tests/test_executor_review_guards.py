from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import yaml  # noqa: F401
except ModuleNotFoundError:
    sys.modules["yaml"] = types.SimpleNamespace()

from core_architecture.executor import ExecutorAgent
from core_architecture.orchestrator import WorkflowOrchestrator


class ExecutorReviewGuardTests(unittest.TestCase):
    def test_invalid_rewrite_keeps_prior_errors_and_evidence(self) -> None:
        agent = ExecutorAgent.__new__(ExecutorAgent)
        iteration = {"static_check_rewrite_rounds": []}

        report = agent._record_rewrite_validation_failure(
            critique_report={"summary": "original", "errors": ["prior error"], "warnings": []},
            iteration=iteration,
            round_number=2,
            rewrite_payload={"main_program": "print('incomplete')"},
            rewrite_trace=[{"stage": "executor_rewriter"}],
            static_report={"ok": False},
            validation_error="Rewrite output invalid: missing submit",
        )

        self.assertEqual(report["errors"], ["prior error", "Rewrite output invalid: missing submit"])
        round_record = iteration["static_check_rewrite_rounds"][0]
        self.assertEqual(round_record["rewrite_payload"], {"main_program": "print('incomplete')"})
        self.assertEqual(round_record["validation_error"], "Rewrite output invalid: missing submit")

    def test_submit_guard_requires_clean_bundle_or_human_approval(self) -> None:
        agent = ExecutorAgent.__new__(ExecutorAgent)
        with self.assertRaisesRegex(RuntimeError, "still requires review"):
            agent._require_ready_bundle(
                {"status": "needs_review", "critique": {"errors": ["missing output"]}}
            )

        agent._require_ready_bundle({"status": "ready", "critique": {"errors": []}})
        agent._require_ready_bundle(
            {
                "status": "needs_review",
                "critique": {"errors": ["missing output"]},
                "human_approved": True,
            }
        )

    def test_non_interactive_checkpoint_does_not_approve_review_bundle(self) -> None:
        orchestrator = WorkflowOrchestrator.__new__(WorkflowOrchestrator)
        orchestrator.non_interactive = True
        orchestrator.test_mode = False
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            approved, feedback = orchestrator._checkpoint_executor(
                {
                    "status": "needs_review",
                    "main_program_path": str(tmp_path / "main.py"),
                    "submit_path": str(tmp_path / "submit.sh"),
                    "critique": {"summary": "invalid rewrite", "errors": ["missing submit"], "warnings": []},
                },
                version=1,
            )

        self.assertFalse(approved)
        self.assertIn("missing submit", feedback)


if __name__ == "__main__":
    unittest.main()
