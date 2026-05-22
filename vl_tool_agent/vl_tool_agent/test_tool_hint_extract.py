"""Tests for vl_tool_agent.tool_hint_extract."""

from __future__ import annotations

import unittest

from vl_tool_agent.tool_hint_extract import HintExtractParams, format_fallback_item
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
        self.assertNotIn("TIME:", out)
        self.assertIn("ABCDEF", out)
        self.assertTrue(out.endswith("..."))
        self.assertNotIn("\u2026", out)


class TestOverviewPathDoesNotUseSerper(unittest.TestCase):
    """Structured extract runs only in fallback; this module stays a pure formatter."""

    def test_prose_without_dates_is_plain_fallback(self) -> None:
        p = HintExtractParams(fallback_chars=120)
        body = (
            "This section summarizes general policies and background context. "
            "It does not include specific event times or street addresses."
        ) * 4
        out = format_fallback_item(body, p)
        self.assertNotIn("TIME:", out)
        self.assertNotIn("ADDRESS:", out)
        self.assertLessEqual(len(out), 120)


if __name__ == "__main__":
    unittest.main()
