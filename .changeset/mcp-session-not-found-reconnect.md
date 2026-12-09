---
'@openai/agents-core': patch
---

fix(mcp): Start a new Streamable HTTP MCP session and retry the tool call once when the server answers HTTP 404 for an unknown session id.
