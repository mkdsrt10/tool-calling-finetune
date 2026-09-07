import sqlite3
from pathlib import Path


ROOT = Path(__file__).parent
SCHEMA = ROOT / "sql/schema.sql"
DATABASE = ROOT / "data/fixtures/developer.db"


def main() -> None:
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DATABASE) as connection:
        connection.executescript(SCHEMA.read_text())
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
        ).fetchall()

    print(f"tables: {', '.join(name for (name,) in tables)}")
    print(f"saved to: {DATABASE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
