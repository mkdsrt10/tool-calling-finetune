import json
from pathlib import Path


ROOT = Path(__file__).parent


def main() -> None:
    dataset = json.loads((ROOT / "dataset_manifest.json").read_text())
    synthetic = json.loads((ROOT / "synthetic_manifest.json").read_text())

    source_total = sum(source["target"] for source in dataset["sources"])
    category_total = sum(synthetic["categories"].values())

    assert source_total == dataset["target_total"]
    assert category_total == synthetic["target_total"]
    assert dataset["sources"][-1]["target"] == synthetic["target_total"]
    assert dataset["blocked_training_sources"]

    print(f"dataset target: {source_total:,}")
    print(f"synthetic target: {category_total:,}")
    print(f"synthetic categories: {len(synthetic['categories'])}")
    print("manifest validation: passed")


if __name__ == "__main__":
    main()

