from pathlib import Path

p = Path(__file__).with_name("README.md")
t = p.read_text(encoding="utf-8")
old = "backed by **Serper**."
new = "backed by **SerpAPI** (Google AI Overview when available; organic fallback otherwise)."
if old in t:
    t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
