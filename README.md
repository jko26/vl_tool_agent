# vl-tool-agent

Standalone package: **OpenAI-compatible** chat loop against **vLLM** (e.g. Qwen-VL) with a **`web_search`** tool backed by **[SerpAPI](https://serpapi.com/)** (Google AI Overview when available; organic / optional page fetch otherwise).

This repository was split from a larger project so you can version and install it on its own.

## Install

```bash
cd vl-tool-agent
pip install -e .
```

Recommended extras (same names as before, normalized by pip with hyphens):

```bash
pip install -e ".[vl-agent]"           # adds faster-whisper for video transcription
pip install -e ".[vl-agent-fetch]"     # trafilatura for full-page organic excerpts
pip install -e ".[vl-agent-extract]"   # usaddress for structured address hints
pip install -e ".[modal]"              # only if you use modal_vllm_app.py
```

CLI entry point: **`vl-tool-agent`** (or `python -m vl_tool_agent`).

Copy **`vl_tool_agent/.env.example`** to **`vl_tool_agent/.env`** and set `SERPAPI_API_KEY`, `VLLM_BASE_URL`, etc. See **`vl_tool_agent/README.md`** for the full environment table.

## Development

```bash
python -m unittest vl_tool_agent.test_tool_hint_extract -v
```

## License

Proprietary unless you add a `LICENSE` file.
