import hashlib
import json
import sqlite3
from pathlib import Path


ROOT = Path(__file__).parent
OUTPUT = ROOT / "data/normalized/developer_synthetic_pilot.jsonl"
DATABASE = ROOT / "data/fixtures/developer.db"


def tool(name: str, description: str, properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": "string"} for key in properties},
                "required": list(properties),
            },
        },
    }


SIMPLE = {
    "git": ("git_log", "Read Git history.", "Show the last {n} commits on {branch}.", {"count": "{n}", "branch": "{branch}"}),
    "grep_ripgrep": ("search_text", "Search repository text with ripgrep.", "Find {term} references under {path}.", {"pattern": "{term}", "path": "{path}"}),
    "pytest": ("run_pytest", "Run selected pytest tests.", "Run pytest for {path} with keyword {term}.", {"path": "{path}", "keyword": "{term}"}),
    "docker": ("docker_logs", "Read container logs.", "Show logs for {service} from the last {n} minutes.", {"container": "{service}", "since_minutes": "{n}"}),
    "kubectl": ("kubectl_get", "Get Kubernetes resources.", "List {resource} in the {namespace} namespace.", {"resource": "{resource}", "namespace": "{namespace}"}),
    "npm": ("npm_run", "Run an npm package script.", "Run the {script} npm script in {path}.", {"script": "{script}", "path": "{path}"}),
    "pip": ("pip_install", "Install a Python package.", "Install {package} in the active environment.", {"package": "{package}"}),
    "filesystem": ("read_file", "Read a UTF-8 text file.", "Read {path}.", {"path": "{path}"}),
    "github": ("github_get_pull_request", "Get a GitHub pull request.", "Inspect pull request {n} in {repo}.", {"repository": "{repo}", "number": "{n}"}),
}

VALUES = {
    "n": ["3", "5", "10", "15", "20", "25", "30", "40", "50", "60"],
    "branch": ["main", "develop"], "term": ["TODO", "timeout", "deprecated", "retry"],
    "path": ["src", "tests", "packages/api", "services/web"],
    "service": ["api", "worker", "web"], "resource": ["pods", "deployments", "jobs"],
    "namespace": ["default", "staging", "production"], "script": ["test", "lint", "build", "typecheck"],
    "package": ["pytest", "httpx", "ruff", "pydantic"], "repo": ["acme/platform", "acme/web", "acme/infra"],
}

SQL_CASES = [
    ("List active projects.", "SELECT name FROM projects WHERE active = 1 ORDER BY name"),
    ("Show failed builds.", "SELECT id, project_id, branch FROM builds WHERE status = 'failed'"),
    ("Count unresolved incidents.", "SELECT COUNT(*) AS count FROM incidents WHERE resolved = 0"),
    ("Show production deployments.", "SELECT project_id, version, status FROM deployments WHERE environment = 'production'"),
    ("List critical incidents.", "SELECT title FROM incidents WHERE severity = 'critical'"),
    ("Show builds on main.", "SELECT id, status FROM builds WHERE branch = 'main' ORDER BY id"),
    ("List project owners.", "SELECT name, owner FROM projects ORDER BY name"),
    ("Show unhealthy deployments.", "SELECT id, status FROM deployments WHERE status != 'healthy'"),
    ("Count projects by language.", "SELECT language, COUNT(*) AS count FROM projects GROUP BY language"),
    ("Show open incidents with project names.", "SELECT p.name, i.title FROM incidents i JOIN projects p ON p.id = i.project_id WHERE i.resolved = 0"),
]


def make(category, prompt, tools, calls, behavior, response=None):
    digest = hashlib.sha256(f"{category}\n{prompt}".encode()).hexdigest()[:20]
    return {"id": f"developer_synthetic:{digest}", "source": "developer_synthetic", "category": category,
            "messages": [{"role": "user", "content": prompt}], "tools": tools,
            "expected_tool_calls": calls, "expected_response": response, "behavior": behavior,
            "metadata": {"source_id": digest, "license": "project-owned", "generator": "local-template-pilot-v1"}}


def main():
    rows = []
    for category, (name, description, template, arguments) in SIMPLE.items():
        for index in range(10):
            values = {key: options[index % len(options)] for key, options in VALUES.items()}
            values["path"] = f"{values['path']}/component_{index}"
            values["service"] = f"{values['service']}-{index}"
            values["namespace"] = f"{values['namespace']}-{index}"
            values["package"] = f"{values['package']}==1.{index}.0"
            args = {key: value.format(**values) for key, value in arguments.items()}
            rows.append(make(category, template.format(**values), [tool(name, description, args)],
                             [{"name": name, "arguments": args}], "simple"))

    sql_tool = tool("query_database", "Run a read-only SQLite query.", {"sql": ""})
    with sqlite3.connect(DATABASE) as connection:
        for prompt, query in SQL_CASES:
            connection.execute(query).fetchall()
            rows.append(make("sql", prompt, [sql_tool], [{"name": "query_database", "arguments": {"sql": query}}], "simple"))

    candidates = [tool("search_text", "Search repository text.", {"pattern": "", "path": ""}),
                  tool("read_file", "Read a text file.", {"path": ""}),
                  tool("git_log", "Read Git history.", {"count": "", "branch": ""})]
    for index in range(10):
        rows.append(make("multiple_tools", f"Find FIXME references under module_{index}.", candidates,
                         [{"name": "search_text", "arguments": {"pattern": "FIXME", "path": f"module_{index}"}}], "multiple"))
        rows.append(make("parallel_tools", f"Read README_{index}.md and CHANGELOG_{index}.md.", [candidates[1]],
                         [{"name": "read_file", "arguments": {"path": f"README_{index}.md"}},
                          {"name": "read_file", "arguments": {"path": f"CHANGELOG_{index}.md"}}], "parallel"))
        rows.append(make("no_tool", f"Explain why code review matters in one sentence, version {index}.", candidates, [], "no_tool",
                         "Code review helps teams catch defects, share knowledge, and maintain consistent engineering standards."))

    assert len(rows) == 130
    assert len({row["id"] for row in rows}) == len(rows)
    for row in rows:
        names = {item["function"]["name"] for item in row["tools"]}
        assert all(call["name"] in names for call in row["expected_tool_calls"])
        assert bool(row["expected_tool_calls"]) != bool(row["expected_response"])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"pilot examples: {len(rows)}")
    print(f"saved to: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
