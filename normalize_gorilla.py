import ast
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).parent
INPUT_DIR = ROOT / "data/raw/gorilla_apibench"
OUTPUT = ROOT / "data/normalized/gorilla_apibench.jsonl"
REJECTS = ROOT / "data/normalized/gorilla_apibench_rejects.jsonl"


def instruction(code: str) -> str:
    match = re.search(r"###Instruction:\s*(.*?)\s*###Output:", code, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"['\"]Instruction['\"]:\s*(.*?)\s*,\s*['\"]Output['\"]:", code, re.DOTALL)
    if match:
        return match.group(1).strip()
    raise ValueError("instruction not found")


def callable_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{callable_name(node.value)}_{node.attr}"
    raise ValueError("unsupported callable")


def value(node: ast.expr):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        return ast.unparse(node)


def json_type(item) -> str:
    if isinstance(item, bool):
        return "boolean"
    if isinstance(item, int):
        return "integer"
    if isinstance(item, float):
        return "number"
    if isinstance(item, list):
        return "array"
    if isinstance(item, dict):
        return "object"
    return "string"


def normalize(row: dict) -> dict:
    node = ast.parse(row["api_call"], mode="eval").body
    if not isinstance(node, ast.Call):
        raise ValueError("API expression is not a function call")

    name = re.sub(r"[^A-Za-z0-9_]", "_", callable_name(node.func))
    arguments = {f"arg{index}": value(arg) for index, arg in enumerate(node.args)}
    for keyword in node.keywords:
        if keyword.arg is None:
            raise ValueError("expanded keyword arguments are unsupported")
        arguments[keyword.arg] = value(keyword.value)

    properties = {
        key: {"type": json_type(item)}
        for key, item in arguments.items()
    }
    prompt = instruction(row["code"])
    stable_id = hashlib.sha256(
        f"{row['provider']}\n{prompt}\n{row['api_call']}".encode()
    ).hexdigest()[:20]

    return {
        "id": f"gorilla_apibench:{stable_id}",
        "source": "gorilla_apibench",
        "category": f"api:{row['provider']}",
        "messages": [{"role": "user", "content": prompt}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": row["api_data"].get("description") or "Invoke this API.",
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": list(properties),
                    },
                },
            }
        ],
        "expected_tool_calls": [{"name": name, "arguments": arguments}],
        "expected_response": None,
        "behavior": "simple",
        "metadata": {
            "source_id": stable_id,
            "license": "Apache-2.0",
            "provider": row["provider"],
            "original_api_call": row["api_call"],
            "generator": None,
        },
    }


def main() -> None:
    paths = sorted(INPUT_DIR.glob("*_train.json"))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    accepted = 0
    rejected = 0

    with OUTPUT.open("w") as output, REJECTS.open("w") as rejects:
        for path in paths:
            for line_number, line in enumerate(path.open(), start=1):
                row = json.loads(line)
                try:
                    output.write(json.dumps(normalize(row), ensure_ascii=False) + "\n")
                    accepted += 1
                except (SyntaxError, ValueError) as error:
                    rejects.write(
                        json.dumps(
                            {
                                "source_file": path.name,
                                "line": line_number,
                                "reason": str(error),
                            }
                        )
                        + "\n"
                    )
                    rejected += 1

    print(f"source examples: {accepted + rejected:,}")
    print(f"normalized examples: {accepted:,}")
    print(f"rejected examples: {rejected:,}")
    print(f"saved to: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
