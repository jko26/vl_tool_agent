from pathlib import Path

r = Path("vl_tool_agent/README.md")
t = r.read_text(encoding="utf-8")
old = """vllm serve Qwen/Qwen3-VL-8B-Instruct --host 0.0.0.0 --port 8001 \\
  --max-model-len 16384 \\
  --gpu-memory-utilization 0.85 \\
  --enable-auto-tool-choice \\
  --tool-call-parser qwen3_xml
"""
new = """vllm serve Qwen/Qwen3-VL-8B-Instruct --host 0.0.0.0 --port 8001 \\
  --max-model-len 16384 \\
  --gpu-memory-utilization 0.85 \\
  --enable-auto-tool-choice \\
  --tool-call-parser qwen3_xml \\
  --generation-config vllm
"""
if old in t:
    r.write_text(t.replace(old, new), encoding="utf-8")
    print("readme updated")
else:
    print("readme skip")

p = Path("vl_tool_agent/loop.py")
t2 = p.read_text(encoding="utf-8")
a = 'key = api_key or __import__("os").environ.get("OPENAI_API_KEY") or "EMPTY"'
b = 'key = api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"'
if a in t2:
    p.write_text(t2.replace(a, b), encoding="utf-8")
    print("loop updated")
else:
    print("loop skip")
