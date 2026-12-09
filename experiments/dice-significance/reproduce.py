"""Recompute the reported Dice tests from anonymous signed-rank aggregates."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ALPHA = 0.05
DATASETS = {"ISIC2017": 600, "ISIC2018": 518, "HAM10000": 1495, "PH2": 40}


def doubled_ranks(count, tie_blocks):
    """Recover twice the Wilcoxon midranks, using 1-based tie-block starts."""
    ranks = 2 * np.arange(1, count + 1, dtype=np.int64)
    previous_end = 0
    for block in tie_blocks.split():
        first, length = map(int, block.split(":"))
        last = first + length - 1
        if length < 2 or not previous_end < first <= last <= count:
            raise ValueError(f"Invalid tie block: {block}")
        ranks[first - 1:last] = first + last
        previous_end = last
    return ranks


def exact_two_sided(ranks, observed):
    """Use the distribution of subset sums under independent fair signs."""
    divisor = math.gcd(*map(int, ranks))
    threshold = observed // divisor
    probabilities = np.zeros(threshold + 1)
    probabilities[0] = 1
    upper = 0
    for rank in ranks // divisor:
        extent = upper + 1
        half = probabilities[:extent] * 0.5
        probabilities[:extent] = half
        if rank <= threshold:
            shifted_count = min(extent, threshold - rank + 1)
            probabilities[rank:rank + shifted_count] += half[:shifted_count]
        upper = min(threshold, upper + rank)
    return min(1.0, 2 * float(probabilities.sum()))


def raw_p_value(ranks, positive, negative, calculation):
    if calculation == "exact":
        return exact_two_sided(ranks, min(positive, negative))
    if calculation == "normal":
        # The scale factor of two cancels in the standardized rank sum.
        z_abs = abs(positive - negative) / math.sqrt(float(ranks @ ranks))
        return math.erfc(z_abs / math.sqrt(2))
    raise ValueError(f"Unknown p-value calculation: {calculation}")


def holm(p_values):
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        running_max = min(1.0, max(running_max, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running_max
    return adjusted


def rank_direction(positive, negative):
    if positive > negative:
        return "MFEU-Seg"
    if negative > positive:
        return "Comparator"
    return "Equal rank sums"


def validate(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    families = defaultdict(list)
    counts = Counter()
    identities = {(row["dataset"], row["comparator"]) for row in rows}
    if len(rows) != 40 or len(identities) != 40:
        raise ValueError("Expected 40 unique comparisons")
    for row in rows:
        dataset = row["dataset"]
        count = int(row["paired_observations"])
        nonzero = int(row["nonzero_pairs"])
        if count != DATASETS[dataset] or not 0 < nonzero <= count:
            raise ValueError(f"Unexpected sample count: {row}")
        ranks = doubled_ranks(nonzero, row["tie_blocks"])
        positive = int(2 * float(row["positive_rank_sum"]))
        negative = int(2 * float(row["negative_rank_sum"]))
        if positive + negative != int(ranks.sum()):
            raise ValueError(f"Incorrect signed-rank totals: {row}")
        direction = rank_direction(positive, negative)
        if direction != row["observed_rank_direction"]:
            raise ValueError(f"Incorrect rank direction: {row}")
        raw = raw_p_value(ranks, positive, negative, row["raw_p_calculation"])
        if not math.isclose(raw, float(row["p_raw"]), rel_tol=5e-12):
            raise ValueError(f"Raw p-value differs for {dataset}, {row['comparator']}")
        families[dataset].append((row, raw))
    if set(families) != set(DATASETS):
        raise ValueError("Missing dataset")
    for family in families.values():
        if len(family) != 10:
            raise ValueError("Expected ten Holm comparisons per dataset")
        for (row, _), p in zip(family, holm([value for _, value in family])):
            if not math.isclose(p, float(row["p_holm"]), rel_tol=5e-12):
                raise ValueError(f"Holm p-value differs: {row}")
            outcome = row["observed_rank_direction"] if p < ALPHA else "Not significant"
            if outcome != row["holm_outcome"]:
                raise ValueError(f"Holm outcome differs: {row}")
            counts[outcome] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", nargs="?", type=Path,
                        default=Path(__file__).with_name("results.csv"))
    counts = validate(parser.parse_args().csv_file)
    print("Verified all 40 comparisons.")
    print(f"Favors MFEU-Seg: {counts['MFEU-Seg']}")
    print(f"Not significant: {counts['Not significant']}")
    print(f"Favors comparator: {counts['Comparator']}")
