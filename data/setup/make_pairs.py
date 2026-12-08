import csv
import os

from deeprtr.paths import DATA_DIR, DATASET_DIR

EEVEE_DIR = DATASET_DIR / "eevee"
CYCLES_DIR = DATASET_DIR / "cycles"
PAIRS_CSV = DATA_DIR / "index" / "pairs.csv"
UNMATCHED_CSV = DATA_DIR / "index" / "unmatched.csv"


def list_files(root):
    """Return a set of paths relative to root (e.g. cone/brushed_steel/.../1.png)."""
    files = set()
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            full = os.path.join(dirpath, name)
            files.add(os.path.relpath(full, root))
    return files


def main():
    PAIRS_CSV.parent.mkdir(parents=True, exist_ok=True)

    eevee_files = list_files(EEVEE_DIR)
    cycles_files = list_files(CYCLES_DIR)

    matched = sorted(eevee_files & cycles_files)
    eevee_only = sorted(eevee_files - cycles_files)
    cycles_only = sorted(cycles_files - eevee_files)

    with open(PAIRS_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["eevee", "cycles"])
        for rel in matched:
            writer.writerow([
                str(EEVEE_DIR.relative_to(DATA_DIR.parent) / rel),
                str(CYCLES_DIR.relative_to(DATA_DIR.parent) / rel),
            ])

    with open(UNMATCHED_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "path"])
        for rel in eevee_only:
            writer.writerow(["eevee", str(EEVEE_DIR.relative_to(DATA_DIR.parent) / rel)])
        for rel in cycles_only:
            writer.writerow(["cycles", str(CYCLES_DIR.relative_to(DATA_DIR.parent) / rel)])

    print(f"Pairs: {len(matched)}")
    print(f"Unmatched eevee: {len(eevee_only)}")
    print(f"Unmatched cycles: {len(cycles_only)}")


if __name__ == "__main__":
    main()
