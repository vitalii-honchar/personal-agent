---
name: create-agent-tool
description: Use when the user asks to build, test, or install a custom tool for a saved agent.
---

# Create a agent tool

## Build and verify

1. Use the shell tool to run Codex non-interactively in the user's specified workspace or, by default, the project workspace. Check that the executable supports `codex exec`, use the `workspace-write` sandbox, and ask Codex to implement and test the tool.
2. Include the contract below in the Codex request. Ask for one JSON object with the same four keys, filled in for the new tool. In every object schema under `parameters`, set `additionalProperties` to `false` and list every property in `required`. Use nullable types for inputs callers can omit by passing `null`.

```json
{
  "name": "search_catalog",
  "description": "Search the catalog for items matching a text query.",
  "parameters": {
    "type": "object",
    "properties": {
      "query": {"type": "string"},
      "category": {"type": ["string", "null"]}
    },
    "required": ["query", "category"],
    "additionalProperties": false
  },
  "cmd": ["/absolute/path/to/python", "/absolute/path/to/search_catalog.py"]
}
```

The runtime executes `cmd` as an argument list and appends the raw tool arguments as one JSON string. Use an executable and script available to the bot, prefer absolute paths for local scripts, and keep credentials in environment variables. Write results to stdout. On failure, exit nonzero and write a useful error to stderr. Verify this command contract before reporting the spec as ready.

## Install when requested

1. Load the saved configuration with `get_agent` using the saved agent name. Keep the current instructions, model, and other tools unless the user requests changes.
2. Merge the new spec by name. Call `update_agent` with `tools_json` set to the complete merged list encoded as JSON. For edits limited to the instructions or model, pass `null` to preserve the saved tools.
3. Wait for the update to succeed. Reread the saved configuration before running any agent task that depends on the new tool.
