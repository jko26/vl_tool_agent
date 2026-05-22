import unittest

from vl_tool_agent.serper_tool import _first_organic_serp_fallback, _truncate_plain_excerpt


class TestTruncatePlainExcerpt(unittest.TestCase):
    def test_short_unchanged(self) -> None:
        self.assertEqual(_truncate_plain_excerpt("hello   world", 100), "hello world")

    def test_truncates_with_ellipsis(self) -> None:
        s = "x" * 600
        out = _truncate_plain_excerpt(s, 500)
        self.assertTrue(out.endswith("..."))
        self.assertEqual(len(out), 500)

    def test_empty(self) -> None:
        self.assertEqual(_truncate_plain_excerpt("", 500), "")
        self.assertEqual(_truncate_plain_excerpt("   ", 10), "")


class TestFirstOrganicSerpFallback(unittest.TestCase):
    def test_skips_empty_items(self) -> None:
        raw = {"organic_results": [{}, {"title": "T", "link": "https://e.com", "snippet": "abc"}]}
        out = _first_organic_serp_fallback(raw, num=3, title_max=80, snippet_max=200)
        self.assertIn("Top organic result", out)
        self.assertIn("T", out)
        self.assertIn("https://e.com", out)
        self.assertIn("abc", out)

    def test_no_organic(self) -> None:
        self.assertEqual(
            _first_organic_serp_fallback({}, num=3, title_max=80, snippet_max=200),
            "",
        )


if __name__ == "__main__":
    unittest.main()
