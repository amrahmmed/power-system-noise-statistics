"""Print an independently reproducible benchmark as CSV."""
import csv
import sys
from powernoise.benchmark import detection_benchmark


def main():
    rows = detection_benchmark()
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
