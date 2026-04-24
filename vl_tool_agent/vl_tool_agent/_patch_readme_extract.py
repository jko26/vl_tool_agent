from pathlib import Path

p = Path(__file__).resolve().parent / "README.md"
t = p.read_text(encoding="utf-8")
old = """| `VL_WEB_SEARCH_STRUCTURED_EXTRACT` | (off) | When **no** AI Overview, replace long organic / fetched text with short `[time]` / `[address]` excerpts around detected spans (character windows). |
| `VL_EXTRACT_WINDOW_BEFORE` | `60` | Characters of context before each match. |
| `VL_EXTRACT_WINDOW_AFTER` | `100` | Characters of context after each match. |
| `VL_EXTRACT_MAX_PER_LABEL` | `4` | Max lines per label (`time` / `address`) per organic result. |
| `VL_EXTRACT_FALLBACK_CHARS` | `350` | When no time/address hit, paste this many chars of the original body; set `0` for none. |
"""
new = """| `VL_WEB_SEARCH_STRUCTURED_EXTRACT` | (off) | When **no** AI Overview, compress each organic row (or fetched page excerpt) to `TIME:` / `ADDRESS:` lines with short windows around regex matches; otherwise a plain slice of the body. Install `pip install -e \".[vl-agent-extract]\"` for optional **usaddress**-validated street lines. |
| `VL_EXTRACT_WINDOW_BEFORE` | `60` | Characters of context before each match (per excerpt). |
| `VL_EXTRACT_WINDOW_AFTER` | `100` | Characters of context after each match. |
| `VL_EXTRACT_MAX_PER_LABEL` | `4` | Max `TIME:` lines plus max `ADDRESS:` lines per result (each capped separately). |
| `VL_EXTRACT_FALLBACK_CHARS` | `350` | When no time/address hit, include up to this many characters of the original body (ASCII `...` when truncated); `0` means omit plain fallback (title/link only if the body is empty). |
"""
if old not in t:
    raise SystemExit("README block not found")
p.write_text(t.replace(old, new), encoding="utf-8")
print("readme ok")
