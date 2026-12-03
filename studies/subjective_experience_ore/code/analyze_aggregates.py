"""Reproduce displayed differences and sharp bounds from reported marginals only."""
from decimal import Decimal
from pathlib import Path
import csv

def preference_bounds(n: int, a: int, b: int) -> dict[str, int]:
    if n < 1 or not (0 <= a <= n and 0 <= b <= n):
        raise ValueError("Invalid marginal counts")
    lo, hi = max(0, a + b - n), min(a, b)
    return {"both_min": lo, "both_max": hi, "changed_min": a+b-2*hi, "changed_max": a+b-2*lo}

def main() -> None:
    root = Path(__file__).resolve().parents[1]  # study folder
    with (root / "results" / "reported_aggregates.csv").open(encoding="utf-8", newline="") as handle:
        data = list(csv.DictReader(handle))
    with (root / "results" / "derived_changes.csv").open("w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["outcome", "block_1", "block_2", "change"])
        for r in data:
            a, b = Decimal(r["block_1"]), Decimal(r["block_2"])
            w.writerow([r["outcome"], a, b, b-a])
    quieter = next(r for r in data if r["outcome"] == "Prefer quieter conditions")
    n, a, b = 40, int(quieter["block_1"]), int(quieter["block_2"])
    bounds = preference_bounds(n, a, b)
    with (root / "results" / "preference_bounds.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=["n", "block_1_yes", "block_2_yes", *bounds])
        w.writeheader(); w.writerow(dict(n=n, block_1_yes=a, block_2_yes=b, **bounds))
    print(bounds)

if __name__ == "__main__":
    main()
