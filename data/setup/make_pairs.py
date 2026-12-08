import csv
import os

EEVEE_DIR = "../eevee"
CYCLES_DIR = "../cycles"
PAIRS_CSV = "../index/pairs.csv"
UNMATCHED_CSV = "../index/unmatched.csv"

def list_files(root):
    """Return a set of paths relative to root (e.g. cone/brushed_steel/.../1.png)."""
    files = set()
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            full = os.path.join(dirpath, name)
            files.add(os.path.relpath(full, root))
    return files


def main():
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
                os.path.join("data", EEVEE_DIR, rel),
                os.path.join("data", CYCLES_DIR, rel),
            ])

    with open(UNMATCHED_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "path"])
        for rel in eevee_only:
            writer.writerow(["eevee", os.path.join("data", EEVEE_DIR, rel)])
        for rel in cycles_only:
            writer.writerow(["cycles", os.path.join("data", CYCLES_DIR, rel)])

    print(f"Pairs: {len(matched)}")
    print(f"Unmatched eevee: {len(eevee_only)}")
    print(f"Unmatched cycles: {len(cycles_only)}")


if __name__ == "__main__":
    main()
