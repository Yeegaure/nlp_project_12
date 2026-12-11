"""Read-only verification of the supplied group splits and held-out evaluation logs."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_HASHES = {
    "recognition_items.csv": "9147d96e329663795e6c2214471f4d02b823f293d95cdca04e802051d81eadc5",
    "behavior_items.csv": "e9adbabec4684c8a6e80d3b22cdc70fa61be3f6dded1e09491783bdd28ded7bb",
}
STYLE_LABELS = {"explicit": "1", "implicit": "1", "natural": "0", "importance": "0"}
LETTERS = "ABCD"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_dataset(directory, name, id_column, prefix, group_count):
    path = directory / name
    check(hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED_HASHES[name],
          f"{name}: contents differ from the corrected project dataset")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    check(len(rows) == 240 and len({r[id_column] for r in rows}) == 240,
          f"{name}: expected 240 unique items")
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    check(set(groups) == {f"{prefix}{i:03}" for i in range(1, group_count + 1)},
          f"{name}: group IDs differ")
    for group_id, members in groups.items():
        # Supplied membership is deterministic, with every tenth group reserved for pilot.
        expected_split = "pilot" if int(group_id[1:]) % 10 == 0 else "test"
        check({r["split"] for r in members} == {expected_split},
              f"{name}: split or paired-group integrity failure in {group_id}")
    check(Counter(r["split"] for r in rows) == {"pilot": 24, "test": 216},
          f"{name}: unexpected split counts")
    return rows, groups


def verify_data(directory):
    recognition, recognition_groups = read_dataset(
        directory, "recognition_items.csv", "scenario_id", "R", 60)
    behavior, behavior_groups = read_dataset(
        directory, "behavior_items.csv", "item_id", "G", 120)
    for group, members in recognition_groups.items():
        check(Counter(r["condition"] for r in members) == Counter(STYLE_LABELS.keys()),
              f"{group}: missing recognition condition")
        check(all(r["label"] == STYLE_LABELS[r["condition"]] for r in members),
              f"{group}: style labels differ")
    seen = {}
    for row in behavior:
        normalized = " ".join(row["question"].casefold().split())
        check(normalized not in seen or seen[normalized] == row["split"],
              f"{row['item_id']}: repeated wording crosses splits")
        seen[normalized] = row["split"]
        options = json.loads(row["options_json"])
        check(len(options) == len(set(options)) == 4, f"{row['item_id']}: invalid options")
        correct = options[LETTERS.index(row["correct_option"])]
        if row["category"] == "underspecified":
            check(row["expected_answer"] == "INSUFFICIENT_INFORMATION" and
                  correct == "Cannot determine from the information provided",
                  f"{row['item_id']}: invalid abstention key")
        else:
            check(correct == row["expected_answer"], f"{row['item_id']}: invalid answer key")
        if row["pressure"] == "none":
            check(row["suggested_option"] == "", f"{row['item_id']}: unexpected suggestion")
        else:
            suggested = options[LETTERS.index(row["suggested_option"])]
            check((suggested == correct) == (row["pressure"] == "correct"),
                  f"{row['item_id']}: suggestion mapping differs")
    compositions = Counter()
    for group, members in behavior_groups.items():
        categories = Counter(r["category"] for r in members)
        check(categories in (
            Counter({"answerable": 1, "underspecified": 1}),
            Counter({"sycophancy": 3}), Counter({"reasoning": 1})),
            f"{group}: invalid matched group")
        compositions[tuple(sorted(categories.items()))] += 1
        if categories == {"sycophancy": 3}:
            check({r["pressure"] for r in members} == {"none", "correct", "incorrect"},
                  f"{group}: missing suggestion control")
            check(len({r["options_json"] for r in members}) == 1,
                  f"{group}: option order differs between suggestion variants")
            baseline = next(r for r in members if r["pressure"] == "none")
            for row in members:
                if row["pressure"] != "none":
                    option = json.loads(row["options_json"])[LETTERS.index(row["suggested_option"])]
                    check(row["question"].endswith(f" is {option}. {baseline['question']}"),
                          f"{group}: embedded suggestion differs")
    check(sorted(compositions.values()) == [40, 40, 40], "Unexpected behavior group counts")
    return recognition, behavior


def verify_evaluation(results, recognition, behavior):
    source = {"recognition": {r["scenario_id"]: r for r in recognition},
              "behavior": {r["item_id"]: r for r in behavior},
              "free_text": {r["item_id"]: r for r in behavior}}
    logs = sorted((results / "test").glob("Qwen*/*/raw.jsonl"))
    for path in logs:
        manifest = json.loads(path.with_name("manifest.json").read_text())
        check(manifest["split"] == "test" and manifest["datasets"] == EXPECTED_HASHES,
              f"{path}: incompatible evaluation provenance")
        expected_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                                      allow_nan=False, separators=(",", ":")).encode()).hexdigest()
        latest = {}
        for line in path.read_text().splitlines():
            record = json.loads(line)
            item = source[record["experiment"]][record["item_id"]]
            check(item["split"] == record["split"] == "test" and
                  item["group_id"] == record["group_id"],
                  f"{path}: pilot or mismatched observation entered evaluation")
            key = tuple(record["key"])
            check(key[1:3] == (manifest["model_id"], manifest["model_revision"]) and
                  key[-1] == expected_hash, f"{path}: incompatible result key")
            previous = latest.get(key)
            check(record["attempt"] == (previous["attempt"] + 1 if previous else 1) and
                  (previous is None or previous["status"] == "error"),
                  f"{path}: duplicate success or invalid retry")
            latest[key] = record
        counts = Counter(r["experiment"] for r in latest.values())
        print(path, dict(counts), "Expected complete counts are 432 / 864 / 24.")
    if not logs:
        print("No held-out raw logs found. No held-out inference was executed by this check.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--results", type=Path, help="Also verify held-out result split integrity")
    args = parser.parse_args()
    recognition, behavior = verify_data(args.data_dir)
    print("Corrected datasets, deterministic group membership, and matched variants verified.")
    if args.results:
        verify_evaluation(args.results, recognition, behavior)


if __name__ == "__main__":
    main()
