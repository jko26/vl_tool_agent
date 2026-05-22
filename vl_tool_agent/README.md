# vl_tool_agent (CLI)

Minimal **OpenAI-compatible** client loop against **vLLM** (Qwen-VL) with a **`web_search`** tool backed by **[SerpAPI](https://serpapi.com/)** (Google Search plus **Google AI Overview** when available; the tool body is overview text onlyâ€”no separate Sources listâ€”and falls back to longer organic snippets when there is no overview. Set ``VL_WEB_SEARCH_STRUCTURED_EXTRACT=1`` so that when there is no overview the tool **prefers** deduped ``DATE:`` / ``TIME:`` / ``ADDRESS:`` lines from **HTTPS page fetches**, and otherwise returns a short excerpt from the first fetched page or the top organic SERP hit.

Media is **HTTPS URLs only** (no local `file://` paths). For **TikTok, Instagram, or YouTube** page links, the CLI runs **yt-dlp** like `set15server`â€™s `_ingest_ytdlp_video`: **download + merge to MP4** on **this machine** (needs **ffmpeg** in `PATH` for `bestvideo+bestaudio`), then sends the video as a **`data:video/â€¦;base64,â€¦`** inline URL so **remote vLLM (e.g. Modal) never HTTP-fetches TikTok CDNs**â€”those URLs often return **403** from datacenter IPs. Direct CDN URLs are only used when `VL_SOCIAL_VIDEO_MODE=url` **and** `VLLM_BASE_URL` points at **localhost** (see table below).

## Package layout

| Module | Role |
|--------|------|
| `cli.py` / `__main__.py` | CLI: resolve media, build prompts, run loop, print JSON |
| `loop.py` | vLLM tool loop (`web_search`, `request_visual_context`, finalize JSON) |
| `prompts.py` | System/user/finalize prompt strings and tool-routing policy |
| `schema.py` | Pydantic `ExtractionOutput` and `default_json_schema()` |
| `messages.py` | Multimodal OpenAI content parts and `MEDIA STATE` note |
| `config.py` | `Settings` from environment variables |
| `serper_tool.py` | SerpAPI Google + AI Overview + optional organic page fetch |
| `social_resolve.py` | yt-dlp download, inline `data:` video, caption/transcript context |
| `transcription.py` | faster-whisper after every inline yt-dlp download (`--no-whisper` to skip) |
| `tool_hint_extract/` | Regex/usaddress `DATE:`/`TIME:`/`ADDRESS:` hints for structured search |
| `vllm_gateway.py` | FastAPI: `POST /v1/extract/url` + proxy to internal vLLM |
| `modal_vllm_app.py` | Modal deploy stub for Qwen3-VL + vLLM |
| `modal_extract.py` | HTTP client for Modal extract (303 GET + same-URL polling) |

## Install

```bash
pip install -e ".[vl-agent]"
```

Whisper needs **ffmpeg** on `PATH` and uses the same Python as the CLI. If you use a project venv:

```bash
.venv_vl/bin/python -m vl_tool_agent.cli --video-url "https://…"
```

System `python3` without `faster-whisper` will fail fast with an install hint (or use `--no-whisper` to skip transcription).

Optional structured search hints when AI Overview is missing: `pip install -e ".[vl-agent-extract]"` for **address** parsing (**usaddress**). ``DATE:`` / ``TIME:`` regex hints work without that extra.

The optional dependency key in `pyproject.toml` is `vl_agent`; installers normalize it to **`vl-agent`** for extras. That extra includes **`httpx`** and **`yt-dlp`** for social URL resolution. For TikTok/YouTube merges, install **ffmpeg** and ensure it is on your `PATH` (same as set15serverâ€™s download step). For TikTok/YouTube merges, install **ffmpeg** and ensure it is on your `PATH` (same as set15serverâ€™s download step).


## Config file (optional)

Copy [`vl_tool_agent/.env.example`](vl_tool_agent/.env.example) to `vl_tool_agent/.env` and set `SERPAPI_API_KEY` and any overrides. The CLI loads `vl_tool_agent/.env` at startup when **python-dotenv** is installed (included in the `vl-agent` extra).

## Environment

| Variable | Default | Meaning |
|----------|---------|---------|
| `VLLM_BASE_URL` | `http://127.0.0.1:8001/v1` | OpenAI-compatible base URL (default 8001 if 8000 is busy) |
| `VLLM_MODEL` | `Qwen/Qwen3-VL-8B-Instruct` | Model id passed to vLLM (matches Modal stub; use 4B locally if VRAM is tight) |
| `SERPAPI_API_KEY` | (required for search) | [SerpAPI](https://serpapi.com/manage-api-key) private key (not the same as a Serper.dev key). Legacy env name `SERPER_API_KEY` is only a fallback slotâ€”it must still be a **SerpAPI** key. |
| `OPENAI_API_KEY` | `EMPTY` | Dummy key for vLLM if it does not check auth |
| `MAX_TOOL_ROUNDS` | `80` | Cap on tool-call iterations |
| `SERPER_NUM_RESULTS` | `3` | When there is **no** AI Overview, organic hits from the Google engine (1â€“10). Also sets `num` on the SerpAPI Google request. |
| `SERPER_TITLE_MAX_CHARS` | `240` | Max characters per organic result title in the fallback section. |
| `SERPER_SNIPPET_MAX_CHARS` | `2400` | Max characters per organic `snippet` in the fallback section (Google often returns short snippets; optional `rich_snippet.list` lines may add more when SerpAPI includes them). |
| `SERPER_TOOL_MAX_CHARS` | `8000` | Max total characters for the compact tool body (caps context use). |
| `SERPER_GL` / `SERPER_HL` | `us` / `en` | Google `gl` (country) and `hl` (language) sent on SerpAPI requests. Defaults **US** + **English**; override with env if needed. See [SerpAPI AI Overview](https://serpapi.com/ai-overview). |
| `VLLM_TEMPERATURE` | `0` | Sampling temperature |
| `YTDLP_COOKIES_FILE` / `YTDLP_COOKIES_PATH` | (unset) | Netscape `cookies.txt` for yt-dlp (Instagram often needs this from cloud IPs) |
| `YTDLP_COOKIES_B64` | (unset) | Base64 of that file (e.g. Modal secret); written to temp on first use |
| `VL_SOCIAL_VIDEO_MODE` | `inline` | `inline`: yt-dlp download â†’ base64 data URL (default; required for Modal). `url`: pass yt-dlp CDN URL to vLLM (**only** when `VLLM_BASE_URL` is localhostâ€”never for `*.modal.run`) |
| `VL_INLINE_VIDEO_MAX_BYTES` | `125829120` | Max bytes for inline video (default ~120â€¯MiB) |
| `VL_YTDLP_STREAM_TIMEOUT` | `600` | Seconds for yt-dlp download step |
| `VL_DEBUG_RAW_COMPLETIONS` | (unset) | Set to `1` to log each `chat.completions` response (full JSON) with labels `tool_round` and `finalize_no_tools`, and each tool result (search tool text) with label `VL_DEBUG_TOOL_RESULT`, to **stderr** and to **`raw_completions.log`** (append). Use to verify vLLM output and what was sent back as `role: tool` content. |
| `VL_DEBUG_MEDIA_NOTE` | (unset) | Set to `1` to print the **`Media:`** block (MEDIA STATE + caption/transcript/account) before the tool loop, with a one-line summary (`has_transcript`, char counts). Written to stderr and appended to **`VL_RAW_COMPLETIONS_LOG`**. |
| `VL_RAW_COMPLETIONS_LOG` | `raw_completions.log` | Path appended to when `VL_DEBUG_RAW_COMPLETIONS=1` (same file holds vLLM dumps and tool message bodies). |
| `VL_PARSE_TOOL_XML` | `1` (on) | When `choices[0].message.tool_calls` is empty but `content` contains Qwen-style `<tool_call>...</tool_call>` JSON, parse those blocks and run [`web_search`](vl_tool_agent/serper_tool.py) in the normal tool loop. Set to `0` / `false` / `no` / `off` to disable this client-side fallback. |
| `VL_WEB_SEARCH_ONE_PER_ATTRACTION` | `1` (on) | **`web_search` requires `attraction_key`** (stable id per row). **At most one** live search per key per run; repeats get a skip message (no extra SerpAPI). Composite queries should bundle hours, address, dates, etc. Set `0` / `false` / `no` / `off` for legacy behavior (parallel searches, no `attraction_key`). |
| `VL_FETCH_ORGANIC_URLS` | (on) | When **no** AI Overview, fetch main text from up to **two** top **HTTPS** organic URLs (`httpx` + **trafilatura**). With **`VL_WEB_SEARCH_STRUCTURED_EXTRACT=1`**, merges hints across fetches without re-extracting kinds already found; stops once **`DATE:`**, **`TIME:`**, and **`ADDRESS:`** are all present (or after **`VL_ORGANIC_FETCH_TARGET_SUCCESS`** pages). Set to `0` / `false` / `no` / `off` to skip fetches: non-structured mode then uses SERP snippets only; structured mode has **no** snippet fallback (you only get structured hint lines from fetched pages). Install `pip install -e ".[vl-agent-fetch]"` for full-page excerpts. |
| `VL_ORGANIC_FETCH_MAX_CHARS_PER_URL` | `3500` | Max characters of extracted text per URL (200â€“8000). |
| `VL_ORGANIC_FETCH_MAX_BYTES` | `786432` | Max bytes read per page before parsing (~768 KiB). |
| `VL_ORGANIC_FETCH_TIMEOUT_S` | `10` | Per-URL HTTP timeout in seconds (2â€“60). |
| `VL_AI_OVERVIEW_FOLLOWUP` | `1` (on) | When the first Google response includes an AI Overview **stub** (`page_token` without body text), perform **one** SerpAPI `google_ai_overview` expansion so overview prose is usable. Set `0` / `false` / `no` / `off` to skip that second SerpAPI request (stub may yield no overview text). |
| `VL_WEB_SEARCH_STRUCTURED_EXTRACT` | (off) | When **no** AI Overview, prefers deduped `DATE:` / `TIME:` / `ADDRESS:` lines from **fetched** HTTPS pages. If none match, returns a short excerpt from the **first fetched page**, then falls back to the **top organic SERP** hit (title/link/snippet). Requires **`VL_FETCH_ORGANIC_URLS`** and **vl-agent-fetch** for page text. Defaults **24** characters of context before and after each hint match (`VL_EXTRACT_WINDOW_*`). Install `pip install -e ".[vl-agent-extract]"` for optional **usaddress**-validated street lines. |
| `VL_EXTRACT_WINDOW_BEFORE` | `24` | Extra characters before each regex match in `DATE:` / `TIME:` / `ADDRESS:` (per excerpt). Use `0` for **match only** (no surrounding context). |
| `VL_EXTRACT_WINDOW_AFTER` | `24` | Extra characters after each match. Use `0` for no trailing context. Non-zero windows use optional newline snapping (see `snap_edges_to_newlines` in code). |
| `VL_EXTRACT_MAX_PER_LABEL` | `1` | Max `DATE:`, `TIME:`, and `ADDRESS:` lines per excerpt (`VL_EXTRACT_MAX_PER_LABEL` applies separately to each kind). |
| `VL_EXTRACT_MAX_HINT_CHARS` | `160` | Max length of each hint value (after whitespace collapse). `0` = no cap. Helps when regex spans merge into a long chunk. |
| `VL_EXTRACT_FALLBACK_CHARS` | `350` | When no time/address hit, include up to this many characters of the original body (ASCII `...` when truncated); `0` means omit plain fallback (title/link only if the body is empty). |
| `VL_STRUCTURED_FALLBACK_CHARS` | `500` | When structured extract finds no structured `DATE:`/`TIME:`/`ADDRESS:` lines after fetch, max characters from the **first successful** fetched page body (whitespace-collapsed). Then SERP top hit if fetch unavailable or excerpt empty. |
| `VL_DEFER_VIDEO_ATTACHMENT` | `1` (on) | Defer attaching video frames on the first turn: expose caption/transcript/account in the media note and let the model call `request_visual_context` when needed. Legacy alias: `VL_VISUAL_AUTONOMY`. |
| `VL_MAX_VISUAL_REQUESTS` | `1` | Max accepted `request_visual_context` calls per run (guard against escalation loops). |

## Debug: raw `chat.completions` responses

The CLI **truncates** `raw_completions.log` (or **`VL_RAW_COMPLETIONS_LOG`**) on **each** run so a new session starts with an empty file; debug output is then **appended** when `VL_DEBUG_RAW_COMPLETIONS=1` or `VL_DEBUG_MEDIA_NOTE=1`.

Set **`VL_DEBUG_MEDIA_NOTE=1`** to print the resolved `Media:` block (including `caption:` / `transcript:` when Whisper ran) before the first vLLM call. The header reports `has_transcript` and character counts.

Set `VL_DEBUG_RAW_COMPLETIONS=1` when running the CLI. [`vl_tool_agent/loop.py`](vl_tool_agent/loop.py) logs the **entire** OpenAI SDK response object after each completion (tool rounds and the final no-tools pass). Inspect:

- `choices[0].message.tool_calls` vs `content` â€” if `tool_calls` is `null` or `[]` while `<tool_call>...</tool_call>` XML appears in `content`, the loop still runs the search tool when **`VL_PARSE_TOOL_XML`** is on (default): it parses those blocks and continues the tool round. Disable with `VL_PARSE_TOOL_XML=0` if parsing misbehaves.

With `VL_DEBUG_RAW_COMPLETIONS=1`, **`raw_completions.log`** in the current working directory receives the same blocks as stderr (vLLM responses plus `VL_DEBUG_TOOL_RESULT` JSON with `tool_call_id`, `name`, and `content` â€” the string passed to the model after the tool runs). Override the path with **`VL_RAW_COMPLETIONS_LOG`**. Avoid also redirecting stderr to that same path or lines will be duplicated (the loop writes each block to stderr and appends it to the file).

## vLLM: Qwen3 / `qwen3_xml` and `tool_calls`

These upstream threads are relevant when **tools show up only in `message.content`** as `<tool_call>...</tool_call>` XML:

| Topic | Link |
|-------|------|
| Tool calls lost when XML is inside `<redacted_thinking>` / reasoning (non-streaming); interaction with reasoning parser | [vllm#39056](https://github.com/vllm-project/vllm/issues/39056) |
| Fix promoting embedded tool calls out of reasoning (PR) | [vllm#39055](https://github.com/vllm-project/vllm/pull/39055) |
| Qwen3.5 chat template vs tool parser (`tojson` / `string`) | [vllm#38885](https://github.com/vllm-project/vllm/issues/38885) |

**vLLM 0.19.0** ([release](https://github.com/vllm-project/vllm/releases/tag/v0.19.0)) added Qwen3-related pieces; patch releases after 0.19 may improve tool parsingâ€”check [releases](https://github.com/vllm-project/vllm/releases) for your pinned version.

**Modal stub** uses `--tool-call-parser qwen3_xml` and `--generation-config vllm` so per-request `temperature` from the client is not overridden by the HF checkpointâ€™s `generation_config.json` ([`modal_vllm_app.py`](vl_tool_agent/modal_vllm_app.py)).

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

On **~12 GiB** cards (or WSL), the default **0.9** GPU memory target can fail with: *Free memory â€¦ is less than desired GPU memory utilization*. Lower **`--gpu-memory-utilization`** (e.g. `0.85` or `0.8`) and/or **`--max-model-len`** until the engine starts. Quit other GPU apps first.

**vLLM 0.19+:** the legacy `qwen` tool-call parser was removed. For **Qwen3-VL**, use **`qwen3_xml`** (XML-style tool blocks in the chat template). Do **not** use `qwen3_coder` for VL; that targets Qwen3-**Coder** text models.

Allowed parsers depend on your vLLM version (error message lists them). For **more** VRAM headroom at 8B, try `Qwen/Qwen3-VL-32B-Instruct` (heavier).

**About "Qwen 3.6 VL":** Open-weights IDs on Hugging Face are **`Qwen3-VL`** (e.g. `Qwen/Qwen3-VL-8B-Instruct`). Some **cloud APIs** use marketing names like "3.6"; that is still served as a concrete model id. Set **`VLLM_MODEL`** to the exact id your vLLM server loads (HF repo name, AWQ fork, or provider-specific tag). This agent only talks to an OpenAI-compatible `/v1` endpoint.

## Run the agent (terminal 2)

```bash
export VLLM_BASE_URL=http://127.0.0.1:8001/v1
export SERPAPI_API_KEY=your_serpapi_key_here
python -m vl_tool_agent --image-url 'https://example.com/flyer.jpg'
```

**Video:** pass a **TikTok / Instagram / YouTube** share URL or a **direct** `https://â€¦mp4` link. The CLI resolves page links with **yt-dlp** before calling vLLM. Quote URLs that contain **`&`**.

```bash
python -m vl_tool_agent --video-url 'https://www.tiktok.com/@user/video/123...' --print-raw
```

**`--no-video-resolve`:** skip yt-dlp and send `--video-url` as-is (for a CDN URL you know vLLM can fetch).

Optional: `--schema-file my_schema.json` (JSON Schema). Default schema matches `ExtractionOutput` in `vl_tool_agent/schema.py` (events with `event.recurrence_pattern`, dates/times, etc.). Each `attractions[].type` is `food`, `event`, or `place`; prompts ask the model to add a duplicate venue row (`food` or `place`) when an `event` sits somewhere people would plausibly visit outside that event (skipped for generic arenas, stadiums, etc.).

**Modal:** deploy the stub [`modal_vllm_app.py`](modal_vllm_app.py) (Qwen3-VL **8B**, vLLM 0.19, `qwen3_xml`). It mounts a named Volume (`vl-tool-agent-vllm-cache` at `/cache`) and sets `HF_HOME`, `VLLM_CACHE_ROOT`, and `TRITON_CACHE_DIR` there so Hugging Face weights and compile caches survive container restarts (first cold start still populates the volume). If startup hits OOM, lower `MAX_MODEL_LEN` or `GPU_MEMORY_UTILIZATION` in Modal env for that function.

**Prefer deploy for scripts and shared URLs**; use `modal serve` only when you are iterating on code and need hot reload. Serve dev URLs (`*-serve-dev.modal.run`) can return **303** with `Location` containing `__modal_function_call_id`; **`curl -L` with POST** often fails with `modal-http: bad redirect method` (Modal edge behavior, not the FastAPI app).

Deploy from the directory that **contains** the `vl_tool_agent` package (monorepo root), using **module** mode so the whole package is mounted:

```bash
pip install modal
modal deploy -m vl_tool_agent.modal_vllm_app
```

File-path `modal deploy vl_tool_agent/modal_vllm_app.py` can work if your layout matches; module mode is the canonical entry (see docstring in [`modal_vllm_app.py`](modal_vllm_app.py)).

Copy the HTTPS URL Modal prints (ends in `.modal.run`). Point the agent at OpenAI `/v1`:

```bash
export VLLM_BASE_URL=https://<your-url>.modal.run/v1
```

### `POST /v1/extract/url` without manual redirect curls

The gateway serves `POST /v1/extract/url` with JSON `{"url":"https://..."}` (optional header `X-Internal-Key` if `VLLM_INTERNAL_KEY` is set on the function). Modal often returns **303** with `Location` containing `__modal_function_call_id`. Per **HTTP 303**, the follow-up must be a **GET** to that `Location` (a second **POST** there returns `modal-http: bad redirect method`). **Do not** use `curl -L` on the initial POST. The `modal_extract` helper does **POST** then **GET**; for raw `curl`, `POST` once, read `Location`, then `GET` that URL (see below).

```bash
# From monorepo root (parent of the vl_tool_agent package directory):
export VLLM_BASE_URL=https://<your-url>.modal.run/v1   # or MODAL_EXTRACT_BASE
python -m vl_tool_agent.modal_extract --url 'https://www.tiktok.com/...'
# or (from same monorepo root):
./vl_tool_agent/scripts/modal_extract.sh --url 'https://www.tiktok.com/...'
# or, if you use the copy at the monorepo scripts/ folder:
./scripts/modal_extract.sh --url 'https://www.tiktok.com/...'
```

From the **parent** monorepo (the folder that contains `vl_tool_agent/`), use `vl_tool_agent/scripts/modal_extract.sh` or the top-level `scripts/modal_extract.sh` beside other repo scripts. Flags: `--pretty` for indented JSON; `-v` / `--verbose` logs each hop (POST then GET on 303); `--probe` runs a small dummy extract through the same redirect chain.

**Manual `curl` (two steps, no `-L`):** after the first `POST`, use **`GET` for `Location`**, not another `POST`:

```bash
# 1) POST; note the Location: line from -D (full https URL with __modal_function_call_id=...).
# 2) GET that URL (add -H "X-Internal-Key: ..." if you use it on the function):
curl -sS -X POST -H "Content-Type: application/json" -H "X-Internal-Key: $VLLM_INTERNAL_KEY" \
  -d '{"url":"https://example.com"}' -D - -o /dev/null "https://<host>.modal.run/v1/extract/url"
curl -sS -H "X-Internal-Key: $VLLM_INTERNAL_KEY" "PASTE_LOCATION_URL_HERE"
```

The second line must be a plain **`GET`** (no `-X POST`, no `-d`). For real use, prefer `python -m vl_tool_agent.modal_extract` so you do not paste URLs by hand.

**Probe** (compare **deployed** `*.modal.run` vs **serve-dev** first hop):

```bash
python -m vl_tool_agent.modal_extract --probe -v --base https://<host>.modal.run/v1
```

To compare with raw `curl` (headers only, first hop):

```bash
curl -sS -D - -o NUL -X POST -H "Content-Type: application/json" \
  -d '{"url":"https://example.com"}' "https://<host>.modal.run/v1/extract/url"
```

On Linux or macOS, use `-o /dev/null` instead of `-o NUL`.


Run **yt-dlp on your laptop** so the request uses a direct video URL; Modal vLLM never sees your TikTok HTML or your disk paths.

## Library use

```python
from vl_tool_agent.config import load_settings
from vl_tool_agent.loop import run_tool_loop
from vl_tool_agent.messages import build_user_content, media_note_for_prompt
from vl_tool_agent.prompts import format_schema_for_prompt, user_prompt
from vl_tool_agent.schema import default_json_schema
from vl_tool_agent.social_resolve import resolve_video_url_for_vllm

schema = default_json_schema()
img = "https://example.com/flyer.jpg"
vid = resolve_video_url_for_vllm("https://www.tiktok.com/...")
text = user_prompt(
    schema_text=format_schema_for_prompt(schema),
    media_note=media_note_for_prompt(image_url=img, video_url=vid),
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
## Deferred video attachment

When `VL_DEFER_VIDEO_ATTACHMENT=1` (default) and `--video-url` is provided, the CLI resolves social metadata/transcript first but does not attach video frames in the initial request. The user prompt exposes structured media state (`deferred_video_available: true`); the system prompt routes `request_visual_context` when needed.

- CLI flags: `--defer-video-attachment` and `--no-defer-video-attachment` (legacy: `--visual-autonomy` / `--no-visual-autonomy`)
- Tool behavior: `request_visual_context(reason)` returns one of `VISUAL_CONTEXT_ENABLED`, `VISUAL_CONTEXT_ALREADY_ENABLED`, `VISUAL_CONTEXT_UNAVAILABLE`, or `VISUAL_CONTEXT_REQUEST_LIMIT_REACHED`
- Existing `web_search` autonomy and final JSON-only response contract remain unchanged
