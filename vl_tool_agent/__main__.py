"""Allow ``python -m vl_tool_agent`` (delegates to :func:`vl_tool_agent.cli.main`)."""

from vl_tool_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
