from pathlib import Path

p = Path(__file__).with_name("README.md")
t = p.read_text(encoding="utf-8")
t = t.replace("for VL\u2014that", "for VL; that")
t = t.replace("model id\u2014set", "model id. Set")
# normalize curly quotes in About line if present
for a, b in (
    ("\u201c", '"'),
    ("\u201d", '"'),
    ("\u2018", "'"),
    ("\u2019", "'"),
):
    t = t.replace(a, b)
p.write_text(t, encoding="utf-8")
print("fixed")
