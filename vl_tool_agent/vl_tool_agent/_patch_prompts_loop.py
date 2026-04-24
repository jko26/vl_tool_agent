"""One-off patch script; delete after use."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
p = ROOT / "prompts.py"
text = p.read_text(encoding="utf-8")
if "finalize_json_user_message" not in text:
    block = '''

def finalize_json_user_message() -> str:
    """Appended before a no-tools completion so the model cannot request tools."""
    return (
        "Tools are disabled for this message. Using the conversation and any web_search results above, "
        "output exactly one JSON object matching the schema from the first user message. "
        "No tools, no XML, no markdown code fences, no explanation - only the raw JSON object."
    )
'''
    text = text.replace("def format_schema_for_prompt", block + "\ndef format_schema_for_prompt", 1)
dup = (
    '"Incorporate web_search results into the JSON; do not end the turn with tool calls or XML. "\n        '
    '"Incorporate web_search results into the JSON; do not end the turn with tool calls or XML. "\n'
)
if dup in text:
    text = text.replace(
        dup,
        '"Incorporate web_search results into the JSON; do not end the turn with tool calls or XML. "\n',
        1,
    )
p.write_text(text, encoding="utf-8", newline="\n")
print("ok")
