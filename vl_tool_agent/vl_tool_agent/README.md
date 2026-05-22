# vl_tool_agent (CLI)

Minimal **OpenAI-compatible** client loop against **vLLM** (Qwen-VL) with a **`web_search`** tool backed by **[SerpAPI](https://serpapi.com/)** (Google Search plus **Google AI Overview** when available; the tool body is overview text only—no separate Sources list—and falls back to longer organic snippets when there is no overview. Set ``VL_WEB_SEARCH_STRUCTURED_EXTRACT=1`` to compress that fallback to short ``TIME:`` / ``ADDRESS:`` excerpt lines instead of full snippets.

Media is **HTTPS URLs only** (no local `file://` paths). For **TikTok, Instagram, or YouTube** page links, the CLI runs **yt-dlp** like `set15server`’s `_ingest_ytdlp_video`: **download + merge to MP4** on **this machine** (needs **ffmpeg** in `PATH` for `bestvideo+bestaudio`), then sends the video as a **`data:video/…;base64,…`** inline URL so **remote vLLM (e.g. Modal) never HTTP-fetches TikTok CDNs**—those URLs often return **403** from datacenter IPs. Direct CDN URLs are only used when `VL_SOCIAL_VIDEO_MODE=url` **and** `VLLM_BASE_URL` points at **localhost** (see table below).

## Install

```bash
pip install -e ".[vl-agent]"
```

Optional structured search hints when AI Overview is missing: `pip install -e ".[vl-agent-extract]"` for **address** parsing (**usaddress**). ``TIME:`` hints work without that extra.

The optional dependency key in `pyproject.toml` is `vl_agent`; installers normalize it to **`vl-agent`** for extras. That extra includes **`httpx`** and **`yt-dlp`** for social URL resolution. For TikTok/YouTube merges, install **ffmpeg** and ensure it is on your `PATH` (same as set15server’s download step). For TikTok/YouTube merges, install **ffmpeg** and ensure it is on your `PATH` (same as set15server’s download step).


## Config file (optional)

Copy [`vl_tool_agent/.env.example`](vl_tool_agent/.env.example) to `vl_tool_agent/.env` and set `SERPAPI_API_KEY` and any overrides. The CLI loads `vl_tool_agent/.env` at startup when **python-dotenv** is installed (included in the `vl-agent` extra).

## Environment

| Variable | Default | Meaning |
|----------|---------|---------|
| `VLLM_BASE_URL` | `http://127.0.0.1:8001/v1` | OpenAI-compatible base URL (default 8001 if 8000 is busy) |
| `VLLM_MODEL` | `Qwen/Qwen3-VL-8B-Instruct` | Model id passed to vLLM (matches Modal stub; use 4B locally if VRAM is tight) |
| `SERPAPI_API_KEY` | (required for search) | [SerpAPI](https://serpapi.com/manage-api-key) private key (not the same as a Serper.dev key). Legacy env name `SERPER_API_KEY` is only a fallback slot—it must still be a **SerpAPI** key. |
| `OPENAI_API_KEY` | `EMPTY` | Dummy key for vLLM if it does not check auth |
| `MAX_TOOL_ROUNDS` | `80` | Cap on tool-call iterations |
| `SERPER_NUM_RESULTS` | `3` | When there is **no** AI Overview, organic hits from the Google engine (1–10). Also sets `num` on the SerpAPI Google request. |
| `SERPER_TITLE_MAX_CHARS` | `240` | Max characters per organic result title in the fallback section. |
| `SERPER_SNIPPET_MAX_CHARS` | `2400` | Max characters per organic `snippet` in the fallback section (Google often returns short snippets; optional `rich_snippet.list` lines may add more when SerpAPI includes them). |
| `SERPER_TOOL_MAX_CHARS` | `8000` | Max total characters for the compact tool body (caps context use). |
| `SERPER_GL` / `SERPER_HL` | `us` / `en` | Google `gl` (country) and `hl` (language) sent on SerpAPI requests. Defaults **US** + **English**; override with env if needed. See [SerpAPI AI Overview](https://serpapi.com/ai-overview). |
| `VLLM_TEMPERATURE` | `0` | Sampling temperature |
| `YTDLP_COOKIES_FILE` / `YTDLP_COOKIES_PATH` | (unset) | Netscape `cookies.txt` for yt-dlp (Instagram often needs this from cloud IPs) |
| `YTDLP_COOKIES_B64` | (unset) | Base64 of that file (e.g. Modal secret); written to temp on first use |
| `VL_SOCIAL_VIDEO_MODE` | `inline` | `inline`: yt-dlp download → base64 data URL (default; required for Modal). `url`: pass yt-dlp CDN URL to vLLM (**only** when `VLLM_BASE_URL` is localhost—never for `*.modal.run`) |
| `VL_INLINE_VIDEO_MAX_BYTES` | `125829120` | Max bytes for inline video (default ~120 MiB) |
| `VL_YTDLP_STREAM_TIMEOUT` | `600` | Seconds for yt-dlp download step |
| `VL_DEBUG_RAW_COMPLETIONS` | (unset) | Set to `1` to log each `chat.completions` response (full JSON) with labels `tool_round` and `finalize_no_tools`, and each tool result (search tool text) with label `VL_DEBUG_TOOL_RESULT`, to **stderr** and to **`raw_completions.log`** (append). Use to verify vLLM output and what was sent back as `role: tool` content. |
| `VL_RAW_COMPLETIONS_LOG` | `raw_completions.log` | Path appended to when `VL_DEBUG_RAW_COMPLETIONS=1` (same file holds vLLM dumps and tool message bodies). |
| `VL_PARSE_TOOL_XML` | `1` (on) | When `choices[0].message.tool_calls` is empty but `content` contains Qwen-style `<tool_call>...</tool_call>` JSON, parse those blocks and run [`web_search`](vl_tool_agent/serper_tool.py) in the normal tool loop. Set to `0` / `false` / `no` / `off` to disable this client-side fallback. |
| `VL_FETCH_ORGANIC_URLS` | (on) | When **no** AI Overview, fetch main text from up to **two** top **HTTPS** organic URLs (`httpx` + **trafilatura**). Set to `0` / `false` / `no` / `off` to use SERP snippets only (faster, no page fetch). Install `pip install -e ".[vl-agent-fetch]"` for full-page excerpts. |
| `VL_ORGANIC_FETCH_MAX_CHARS_PER_URL` | `3500` | Max characters of extracted text per URL (200–8000). |
| `VL_ORGANIC_FETCH_MAX_BYTES` | `786432` | Max bytes read per page before parsing (~768 KiB). |
| `VL_ORGANIC_FETCH_TIMEOUT_S` | `10` | Per-URL HTTP timeout in seconds (2–60). |
| `VL_WEB_SEARCH_STRUCTURED_EXTRACT` | (off) | When **no** AI Overview, compress each organic row (or fetched page excerpt) to `TIME:` / `ADDRESS:` lines with short windows around regex matches; otherwise a plain slice of the body. Install `pip install -e ".[vl-agent-extract]"` for optional **usaddress**-validated street lines. |
| `VL_EXTRACT_WINDOW_BEFORE` | `60` | Characters of context before each match (per excerpt). |
| `VL_EXTRACT_WINDOW_AFTER` | `100` | Characters of context after each match. |
| `VL_EXTRACT_MAX_PER_LABEL` | `4` | Max `TIME:` lines plus max `ADDRESS:` lines per result (each capped separately). |
| `VL_EXTRACT_FALLBACK_CHARS` | `350` | When no time/address hit, include up to this many characters of the original body (ASCII `...` when truncated); `0` means omit plain fallback (title/link only if the body is empty). |

## Debug: raw `chat.completions` responses

Set `VL_DEBUG_RAW_COMPLETIONS=1` when running the CLI. [`vl_tool_agent/loop.py`](vl_tool_agent/loop.py) logs the **entire** OpenAI SDK response object after each completion (tool rounds and the final no-tools pass). Inspect:

- `choices[0].message.tool_calls` vs `content` — if `tool_calls` is `null` or `[]` while `<tool_call>...</tool_call>` XML appears in `content`, the loop still runs the search tool when **`VL_PARSE_TOOL_XML`** is on (default): it parses those blocks and continues the tool round. Disable with `VL_PARSE_TOOL_XML=0` if parsing misbehaves.

With `VL_DEBUG_RAW_COMPLETIONS=1`, **`raw_completions.log`** in the current working directory receives the same blocks as stderr (vLLM responses plus `VL_DEBUG_TOOL_RESULT` JSON with `tool_call_id`, `name`, and `content` — the string passed to the model after the tool runs). Override the path with **`VL_RAW_COMPLETIONS_LOG`**. Avoid also redirecting stderr to that same path or lines will be duplicated (the loop writes each block to stderr and appends it to the file).

## vLLM: Qwen3 / `qwen3_xml` and `tool_calls`

These upstream threads are relevant when **tools show up only in `message.content`** as `<tool_call>...</tool_call>` XML:

| Topic | Link |
|-------|------|
| Tool calls lost when XML is inside `<redacted_thinking>` / reasoning (non-streaming); interaction with reasoning parser | [vllm#39056](https://github.com/vllm-project/vllm/issues/39056) |
| Fix promoting embedded tool calls out of reasoning (PR) | [vllm#39055](https://github.com/vllm-project/vllm/pull/39055) |
| Qwen3.5 chat template vs tool parser (`tojson` / `string`) | [vllm#38885](https://github.com/vllm-project/vllm/issues/38885) |

**vLLM 0.19.0** ([release](https://github.com/vllm-project/vllm/releases/tag/v0.19.0)) added Qwen3-related pieces; patch releases after 0.19 may improve tool parsing—check [releases](https://github.com/vllm-project/vllm/releases) for your pinned version.

**Modal stub** uses `--tool-call-parser qwen3_xml` and `--generation-config vllm` so per-request `temperature` from the client is not overridden by the HF checkpoint’s `generation_config.json` ([`modal_vllm_app.py`](vl_tool_agent/modal_vllm_app.py)).

## Run vLLM (terminal 1)

Pin flags to your installed vLLM version. Example (Qwen3-VL **8B**, aligned with Modal deploy):

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct --host 0.0.0.0 --port 8001 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --generation-config vllm
```

On a **small local GPU**, swap the checkpoint for `Qwen/Qwen3-VL-4B-Instruct` and set `VLLM_MODEL` to the same id.

On **~12 GiB** cards (or WSL), the default **0.9** GPU memory target can fail with: *Free memory … is less than desired GPU memory utilization*. Lower **`--gpu-memory-utilization`** (e.g. `0.85` or `0.8`) and/or **`--max-model-len`** until the engine starts. Quit other GPU apps first.

**vLLM 0.19+:** the legacy `qwen` tool-call parser was removed. For **Qwen3-VL**, use **`qwen3_xml`** (XML-style tool blocks in the chat template). Do **not** use `qwen3_coder` for VL; that targets Qwen3-**Coder** text models.

Allowed parsers depend on your vLLM version (error message lists them). For **more** VRAM headroom at 8B, try `Qwen/Qwen3-VL-32B-Instruct` (heavier).

**About "Qwen 3.6 VL":** Open-weights IDs on Hugging Face are **`Qwen3-VL`** (e.g. `Qwen/Qwen3-VL-8B-Instruct`). Some **cloud APIs** use marketing names like "3.6"; that is still served as a concrete model id. Set **`VLLM_MODEL`** to the exact id your vLLM server loads (HF repo name, AWQ fork, or provider-specific tag). This agent only talks to an OpenAI-compatible `/v1` endpoint.

## Run the agent (terminal 2)

```bash
export VLLM_BASE_URL=http://127.0.0.1:8001/v1
export SERPAPI_API_KEY=your_serpapi_key_here
python -m vl_tool_agent --image-url 'https://example.com/flyer.jpg'
```

**Video:** pass a **TikTok / Instagram / YouTube** share URL or a **direct** `https://…mp4` link. The CLI resolves page links with **yt-dlp** before calling vLLM. Quote URLs that contain **`&`**.

```bash
python -m vl_tool_agent --video-url 'https://www.tiktok.com/@user/video/123...' --print-raw
```

**`--no-video-resolve`:** skip yt-dlp and send `--video-url` as-is (for a CDN URL you know vLLM can fetch).

Optional: `--schema-file my_schema.json` (JSON Schema). Default schema matches `ExtractionOutput` in `vl_tool_agent/schema.py` (events with `event.recurrence_pattern`, dates/times, etc.). Each `attractions[].type` is `food`, `event`, or `place`; prompts ask the model to add a duplicate venue row (`food` or `place`) when an `event` sits somewhere people would plausibly visit outside that event (skipped for generic arenas, stadiums, etc.).

**Modal:** deploy the stub [`vl_tool_agent/modal_vllm_app.py`](vl_tool_agent/modal_vllm_app.py) (Qwen3-VL **8B**, vLLM 0.19, `qwen3_xml`). It mounts a named Volume (`vl-tool-agent-vllm-cache` at `/cache`) and sets `HF_HOME`, `VLLM_CACHE_ROOT`, and `TRITON_CACHE_DIR` there so Hugging Face weights and compile caches survive container restarts (first cold start still populates the volume). If startup hits OOM, lower `MAX_MODEL_LEN` or `GPU_MEMORY_UTILIZATION` in Modal env for that function.

```bash
pip install modal
modal deploy vl_tool_agent/modal_vllm_app.py
```

Copy the HTTPS URL Modal prints (ends in `.modal.run`). Point the agent at OpenAI `/v1`:

```bash
export VLLM_BASE_URL=https://<your-url>.modal.run/v1
```

Run **yt-dlp on your laptop** so the request uses a direct video URL; Modal vLLM never sees your TikTok HTML or your disk paths.

## Library use

```python
from vl_tool_agent.config import load_settings
from vl_tool_agent.loop import run_tool_loop
from vl_tool_agent.messages import build_user_content
from vl_tool_agent.prompts import format_schema_for_prompt, user_prompt
from vl_tool_agent.schema import default_json_schema
from vl_tool_agent.social_resolve import resolve_video_url_for_vllm

schema = default_json_schema()
img = "https://example.com/flyer.jpg"
vid = resolve_video_url_for_vllm("https://www.tiktok.com/...")
text = user_prompt(
    schema_text=format_schema_for_prompt(schema),
    media_note=f"image url: {img}; video resolved for vLLM",
)
uc = build_user_content(text=text, image_url=img, video_url=vid)
raw, data = run_tool_loop(user_content=uc, settings=load_settings())
```

## Standalone GitHub repo

To export **only** this package as its own installable repository, from the **parent monorepo** run:

```bash
python scripts/mk_vl_tool_agent_standalone.py
```

That creates **`vl-tool-agent/`** beside **`vl_tool_agent/`** with a root `pyproject.toml`, `README.md`, and `.gitignore`. The monorepo `.gitignore` lists **`vl-tool-agent/`** so it is not committed here; open that folder as its own project, run `git init`, and push to GitHub.