from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.io_utils import extract_json_from_text


class ExtractJsonFromTextTests(unittest.TestCase):
    def test_parses_pure_json_object(self) -> None:
        self.assertEqual(extract_json_from_text('{"answer": 42}'), {"answer": 42})

    def test_parses_json_fenced_block_before_other_text(self) -> None:
        text = 'Explanation first.\n```json\n{"main_program": "print(1)"}\n```\nDone.'
        self.assertEqual(extract_json_from_text(text), {"main_program": "print(1)"})

    def test_ignores_braces_in_explanation_before_json(self) -> None:
        text = 'The output file is cfg_{id}.txt.\n{"main_program": "print(1)", "submit": {}}'
        self.assertEqual(
            extract_json_from_text(text),
            {"main_program": "print(1)", "submit": {}},
        )

    def test_selects_the_last_complete_json_object(self) -> None:
        text = 'draft {"version": 1} final {"version": 2, "nested": {"ok": true}}'
        self.assertEqual(
            extract_json_from_text(text),
            {"version": 2, "nested": {"ok": True}},
        )

    def test_parses_braces_inside_json_string_values(self) -> None:
        text = 'Prefix {"template": "cfg_{id}.txt", "valid": true}'
        self.assertEqual(
            extract_json_from_text(text),
            {"template": "cfg_{id}.txt", "valid": True},
        )

    def test_returns_raw_text_for_invalid_or_missing_json(self) -> None:
        self.assertEqual(extract_json_from_text('not JSON {broken'), {"raw_text": "not JSON {broken"})
        self.assertEqual(extract_json_from_text(''), {})


if __name__ == "__main__":
    unittest.main()
