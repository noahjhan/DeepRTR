import csv
import random

from deeprtr.paths import DATA_DIR

PAIRS_CSV = DATA_DIR / "index" / "pairs.csv"
SEED = 444


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    with open(PAIRS_CSV, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    random.seed(SEED)
    random.shuffle(rows)

    n = len(rows)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    train = rows[:n_train]
    val = rows[n_train:n_train + n_val]
    test = rows[n_train + n_val:]

    index_dir = DATA_DIR / "index"

    write_csv(index_dir / "train.csv", header, train)
    write_csv(index_dir / "validation.csv", header, val)
    write_csv(index_dir / "test.csv", header, test)

    print(f"Total: {n}  Train: {len(train)}  Val: {len(val)}  Test: {len(test)}")


if __name__ == "__main__":
    main()
