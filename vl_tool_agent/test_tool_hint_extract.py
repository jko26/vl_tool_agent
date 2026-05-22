"""Tests for vl_tool_agent.tool_hint_extract."""

from __future__ import annotations

import unittest

from vl_tool_agent.tool_hint_extract import (
    HintExtractParams,
    format_fallback_item,
    hint_block_has_date_time_address_complete,
    hint_block_has_date_time_and_address,
    hint_block_has_time_and_address,
)
from vl_tool_agent.tool_hint_extract.time_spans import find_time_date_spans


class TestTimeSpans(unittest.TestCase):
    def test_find_time(self) -> None:
        text = "Join us on April 11, 2026 from 9:00 am to 11:00 am at the park."
        spans = find_time_date_spans(text)
        self.assertTrue(spans)

    def test_format_includes_time_window(self) -> None:
        p = HintExtractParams(
            window_before=10,
            window_after=20,
            max_per_label=2,
            fallback_chars=0,
        )
        body = "Race starts April 11, 2026 at 9:00 am at the corner."
        out = format_fallback_item(body, p)
        self.assertIn("DATE:", out)
        self.assertIn("TIME:", out)
        self.assertIn("April", out)


class TestAddressOptional(unittest.TestCase):
    def test_address_line_when_usaddress(self) -> None:
        try:
            import usaddress  # noqa: F401
        except ImportError:
            self.skipTest("usaddress not installed")
        p = HintExtractParams(
            window_before=5,
            window_after=30,
            max_per_label=2,
            fallback_chars=0,
        )
        body = "Meet at 1113 S Charles St, Baltimore, MD 21230 before 5pm."
        out = format_fallback_item(body, p)
        self.assertIn("ADDRESS:", out)
        self.assertIn("1113", out)


class TestFallback(unittest.TestCase):
    def test_fallback_when_no_spans(self) -> None:
        p = HintExtractParams(
            window_before=4,
            window_after=4,
            max_per_label=2,
            fallback_chars=80,
        )
        body = "ABCDEFGHIJ" * 20
        out = format_fallback_item(body, p)
        self.assertNotIn("DATE:", out)
        self.assertNotIn("TIME:", out)
        self.assertIn("ABCDEF", out)
        self.assertTrue(out.endswith("..."))
        self.assertNotIn("\u2026", out)


class TestMaxPerLabel(unittest.TestCase):
    def test_max_per_label_one_caps_time_lines(self) -> None:
        p = HintExtractParams(
            window_before=8,
            window_after=12,
            max_per_label=1,
            fallback_chars=0,
        )
        body = (
            "Early bird April 1, 2026. Main night September 9, 2026 at 8pm "
            "with support."
        )
        out = format_fallback_item(body, p)
        self.assertIn("TIME:", out)
        self.assertEqual(out.count("TIME:"), 1)

    def test_max_per_label_two_emits_two_dates(self) -> None:
        p = HintExtractParams(
            window_before=12,
            window_after=12,
            max_per_label=2,
            fallback_chars=0,
        )
        body = (
            "Early bird April 1, 2026. Main night September 9, 2026 at 8pm "
            "with support."
        )
        out = format_fallback_item(body, p)
        self.assertEqual(out.count("DATE:"), 2)
        self.assertIn("April 1", out)
        self.assertIn("September 9", out)


class TestHintBlockPredicate(unittest.TestCase):
    def test_detects_time_and_address_lines(self) -> None:
        self.assertTrue(
            hint_block_has_time_and_address("TIME: 5pm\nADDRESS: 1 Main St")
        )
        self.assertFalse(hint_block_has_time_and_address("TIME: 5pm"))
        self.assertFalse(hint_block_has_time_and_address(""))

    def test_date_plus_address_counts(self) -> None:
        self.assertTrue(
            hint_block_has_date_time_and_address(
                "DATE: April 1, 2026\nADDRESS: 1 Main St"
            )
        )
        self.assertTrue(hint_block_has_time_and_address("TIME: 5pm\nADDRESS: 1 Main St"))


class TestCompleteTriple(unittest.TestCase):
    def test_requires_all_three_labels(self) -> None:
        self.assertTrue(
            hint_block_has_date_time_address_complete(
                "DATE: April 1, 2026\nTIME: 5pm\nADDRESS: 1 Main St"
            )
        )
        self.assertFalse(
            hint_block_has_date_time_address_complete(
                "DATE: April 1, 2026\nADDRESS: 1 Main St"
            )
        )


class TestOmitLabels(unittest.TestCase):
    def test_omit_date_skips_calendar_regex(self) -> None:
        p = HintExtractParams(max_per_label=1, fallback_chars=0)
        body = "April 11, 2026 at 3pm here."
        full = format_fallback_item(body, p)
        self.assertIn("DATE:", full)
        partial = format_fallback_item(body, p, omit_labels={"DATE"})
        self.assertNotIn("DATE:", partial)
        self.assertIn("TIME:", partial)



class TestOverviewPathDoesNotUseSerper(unittest.TestCase):
    """Structured extract runs only in fallback; this module stays a pure formatter."""

    def test_prose_without_dates_is_plain_fallback(self) -> None:
        p = HintExtractParams(fallback_chars=120)
        body = (
            "This section summarizes general policies and background context. "
            "It does not include specific event times or street addresses."
        ) * 4
        out = format_fallback_item(body, p)
        self.assertNotIn("DATE:", out)
        self.assertNotIn("TIME:", out)
        self.assertNotIn("ADDRESS:", out)
        self.assertLessEqual(len(out), 120)


if __name__ == "__main__":
    unittest.main()
