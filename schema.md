# Normalized example schema

Each JSONL row has this shape:

```json
{
  "id": "source:stable-id",
  "source": "xlam",
  "category": "api",
  "messages": [
    {"role": "user", "content": "User request"}
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "tool_name",
        "description": "What the tool does",
        "parameters": {
          "type": "object",
          "properties": {},
          "required": []
        }
      }
    }
  ],
  "expected_tool_calls": [
    {"name": "tool_name", "arguments": {}}
  ],
  "expected_response": null,
  "behavior": "simple",
  "metadata": {
    "source_id": "original identifier",
    "license": "source license",
    "generator": null
  }
}
```

`behavior` must be one of:

- `simple`: one relevant tool and one call
- `multiple`: choose one or more calls from multiple candidate tools
- `parallel`: independent calls that can execute concurrently
- `no_tool`: answer normally without a call

For `no_tool`, `expected_tool_calls` must be empty. Multiple dependent calls are
stored as `multiple`; only independent calls qualify as `parallel`.

Exactly one target form is active: tool-call rows have one or more
`expected_tool_calls` and a null `expected_response`; no-tool rows have an empty
call list and a non-empty `expected_response`.
