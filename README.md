# vl-tool-agent

Standalone package: OpenAI-compatible chat loop against vLLM with a **web_search** tool (SerpAPI).

## Install

```bash
cd vl-tool-agent
pip install -e .
```

Optional extras:

```bash
pip install -e ".[vl-agent]"
pip install -e ".[vl-agent-fetch]"
pip install -e ".[vl-agent-extract]"
pip install -e ".[modal]"
```

**CLI:** `vl-tool-agent` or `python -m vl_tool_agent`.

Copy **vl_tool_agent/.env.example** to **vl_tool_agent/.env**. Full environment reference: **vl_tool_agent/README.md**.

## Tests

```bash
python -m unittest vl_tool_agent.test_tool_hint_extract -v
```

## GitHub

If this folder was generated without `git`:

```bash
git init
git add -A
git commit -m "Initial commit: vl_tool_agent standalone package"
git remote add origin https://github.com/YOU/REPO.git
git branch -M main
git push -u origin main
```
