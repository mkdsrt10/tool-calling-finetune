import argparse
import json
import random
from pathlib import Path


def json_type(source_type: str) -> str:
    value = source_type.lower()
    if value.startswith(("list", "tuple", "set")):
        return "array"
    if value.startswith("dict"):
        return "object"
    if value.startswith("int"):
        return "integer"
    if value.startswith("float"):
        return "number"
    if value.startswith("bool"):
        return "boolean"
    return "string"


def normalize_tool(tool: dict) -> dict:
    properties = {}
    required = []

    for name, parameter in tool.get("parameters", {}).items():
        source_type = parameter["type"]
        normalized = {
            "type": json_type(source_type),
            "description": parameter["description"],
            "x-source-type": source_type,
        }
        if "default" in parameter:
            normalized["default"] = parameter["default"]
        if "optional" not in source_type.lower() and "default" not in parameter:
            required.append(name)
        properties[name] = normalized

    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/xlam/xlam_function_calling_60k.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/normalized/xlam.jsonl"),
    )
    parser.add_argument("--limit", type=int, default=35_158)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = json.loads(args.input.read_text())
    source_count = len(rows)
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.limit]

    behavior_counts = {"simple": 0, "multiple": 0, "parallel": 0, "no_tool": 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as file:
        for row in rows:
            tools = json.loads(row["tools"])
            answers = json.loads(row["answers"])

            if not answers:
                behavior = "no_tool"
            elif len(answers) > 1:
                behavior = "parallel"
            elif len(tools) > 1:
                behavior = "multiple"
            else:
                behavior = "simple"
            behavior_counts[behavior] += 1

            normalized = {
                "id": f"xlam:{row['id']}",
                "source": "xlam",
                "category": "api",
                "messages": [{"role": "user", "content": row["query"]}],
                "tools": [normalize_tool(tool) for tool in tools],
                "expected_tool_calls": [
                    {"name": answer["name"], "arguments": answer["arguments"]}
                    for answer in answers
                ],
                "expected_response": None,
                "behavior": behavior,
                "metadata": {
                    "source_id": str(row["id"]),
                    "license": "CC-BY-4.0",
                    "generator": "DeepSeek-V2-Chat" if row["id"] <= 33658 else "Mixtral-8x22B-Inst",
                },
            }
            file.write(json.dumps(normalized, ensure_ascii=False) + "\n")

    print(f"source examples: {source_count:,}")
    print(f"normalized examples: {len(rows):,}")
    print(f"behaviors: {behavior_counts}")
    print(f"saved to: {args.output}")


if __name__ == "__main__":
    main()
