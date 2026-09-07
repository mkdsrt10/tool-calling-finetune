import argparse
import json
import random
from pathlib import Path


SHELL_TOOL = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Run a Bash command or script in the current environment.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The Bash command or script to execute."
                }
            },
            "required": ["command"]
        }
    }
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/bash_instruct/bash_dataset.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/normalized/bash_instruct.jsonl"),
    )
    parser.add_argument("--limit", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    by_group = {}
    with args.input.open() as file:
        for line in file:
            row = json.loads(line)
            by_group.setdefault(row["variant_group"], row)

    rows = list(by_group.values())
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as file:
        for row in rows:
            messages = {message["role"]: message["content"] for message in row["messages"]}
            normalized = {
                "id": f"bash_instruct:{row['variant_group']}",
                "source": "bash_instruct",
                "category": f"bash:{row['category']}",
                "messages": [{"role": "user", "content": messages["user"]}],
                "tools": [SHELL_TOOL],
                "expected_tool_calls": [
                    {"name": "run_shell", "arguments": {"command": messages["assistant"]}}
                ],
                "expected_response": None,
                "behavior": "simple",
                "metadata": {
                    "source_id": row["variant_group"],
                    "license": "MIT",
                    "utility": row["utility"],
                    "generator": None
                }
            }
            file.write(json.dumps(normalized, ensure_ascii=False) + "\n")

    print(f"distinct source groups: {len(by_group):,}")
    print(f"normalized examples: {len(rows):,}")
    print(f"saved to: {args.output}")


if __name__ == "__main__":
    main()
