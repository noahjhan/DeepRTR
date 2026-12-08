import csv
import random

PAIRS_CSV = "../index/pairs.csv"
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
    test = rows[n_train + n_val:]  # remainder, so nothing is lost to rounding

    write_csv("../index/train.csv", header, train)
    write_csv("../index/validation.csv", header, val)
    write_csv("../index/test.csv", header, test)

    print(f"Total: {n}  Train: {len(train)}  Val: {len(val)}  Test: {len(test)}")


if __name__ == "__main__":
    main()
