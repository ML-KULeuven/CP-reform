"""Build the instance files of the paper from a checkout of EssenceCatalog.

Usage: python data/prepare_instances.py PATH_TO_ESSENCE_CATALOG

Reads the 256 instances listed in data/instances.csv from the checkout, parses
them with the parser of each problem, and writes
data/<problem>/cpmpy_instances_ortools.json.
"""
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent

# Folder of each problem in EssenceCatalog, below problems/.
ESSENCE_CATALOG = {
    "csplib-prob001-car-sequencing": "csplib-prob001-CarSequencing/params/generated",
    "csplib-prob008-vessel-loading": "csplib-prob008-VesselLoading/params",
    "csplib-prob010-social-golfers": "csplib-prob010-SocialGolfers/params",
    "csplib-prob028-balanced-incomplete-block-design": "csplib-prob028-BIBD/params",
    "csplib-prob030-balanced-academic-curriculum-problem": "csplib-prob030-BACP/params",
    "csplib-prob036-fixed-length-error-correction-codes": "csplib-prob036-FLECC/params/generated",
    "csplib-prob045-covering-array": "csplib-prob045-CoveringArray/params",
    "csplib-prob115-tail-assignment": "csplib-prob115-TailAssignment/params",
}


def load_parser(problem):
    """The parse_essence_content function of a problem's instance_parser.py."""
    path = DATA / problem / "instance_parser.py"
    spec = importlib.util.spec_from_file_location(f"instance_parser_{problem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.parse_essence_content


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main(catalog):
    with open(DATA / "instances.csv", newline="", encoding="utf-8") as handle:
        listed = list(csv.DictReader(handle))

    for problem, folder in ESSENCE_CATALOG.items():
        parse = load_parser(problem)
        rows = []
        for entry in listed:
            if entry["problem"] != problem:
                continue
            raw = (catalog / "problems" / folder / entry["instance"]).read_bytes()
            if sha256(raw) != entry["param_sha256"]:
                raise ValueError(f"{problem}/{entry['instance']} differs from the file used in the paper")
            instance = parse(raw.decode("utf-8"))
            canonical = json.dumps(instance, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            if sha256(canonical.encode("utf-8")) != entry["parsed_sha256"]:
                raise ValueError(f"{problem}/{entry['instance']} parses differently than in the paper")
            rows.append(instance | {
                "filename": entry["instance"],
                # Name under which the split file refers to the instance.
                "source_entry_name": entry["instance"],
                "baseline_solved": True,
                "baseline_time_s": float(entry["baseline_time_s"]),
            })
        rows.sort(key=lambda row: row["filename"])
        target = DATA / problem / "cpmpy_instances_ortools.json"
        target.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"{problem}: {len(rows)} instances")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
