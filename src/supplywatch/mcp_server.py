"""supplywatch as an MCP server, so other agents and MCP clients can use its tools.

    python -m supplywatch.mcp_server

Tools are read from supplywatch's own commands (supplywatch.cli); commands that serve,
send, publish or delete are not offered. See agent_mcp.py.
"""

from __future__ import annotations

from .agent_mcp import serve, tools_for

ENTRIES = ["supplywatch.cli:main"]
NAME = "supplywatch"
VERSION = "0.3.0"


def main() -> None:
    serve(NAME, VERSION, ENTRIES[0], tools_for(ENTRIES))


if __name__ == "__main__":
    main()
