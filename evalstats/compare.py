"""Compare a candidate evaluation run with a baseline run on the same items.

Run files are JSONL, one object per item: {"id": "<item id>", "score": <number>}.
"""

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from evalstats.stats import (
    bayes_paired,
    mcnemar_exact,
    minimum_detectable_effect,
    paired_bootstrap_ci,
    wilson_interval,
)


def load_scores(path: Path) -> dict[str, float]:
    scores: dict[str, float] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{lineno}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{where}: invalid JSON: {error}") from error
        if not isinstance(row, dict) or "id" not in row or "score" not in row:
            raise ValueError(f"{where}: need an object with fields id and score")
        item_id, score = row["id"], row["score"]
        if not (isinstance(item_id, str) and item_id):
            raise ValueError(f"{where}: id must be a non-empty string")
        if (
            isinstance(score, bool)
            or not isinstance(score, int | float)
            or not math.isfinite(score)
        ):
            raise ValueError(f"{where}: score must be a finite number")
        if item_id in scores:
            raise ValueError(f"{where}: duplicate id {item_id!r}")
        scores[item_id] = float(score)
    if not scores:
        raise ValueError(f"{path}: no scores")
    return scores


def compare_runs(
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
    *,
    margin: float = 0.0,
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, object]:
    """Paired comparison of candidate against baseline.

    The decision is "better" when the lower end of the 95% interval of the mean paired
    difference (candidate minus baseline) is above margin, "worse" when the upper end is
    below -margin, and "inconclusive" otherwise.
    """
    if baseline.keys() != candidate.keys():
        only_baseline = sorted(baseline.keys() - candidate.keys())[:5]
        only_candidate = sorted(candidate.keys() - baseline.keys())[:5]
        raise ValueError(
            f"item ids differ: only in baseline {only_baseline}, only in candidate {only_candidate}"
        )
    n = len(baseline)
    if n < 2:
        raise ValueError(f"need at least 2 items, got {n}")
    ids = sorted(baseline)
    base = [baseline[i] for i in ids]
    cand = [candidate[i] for i in ids]
    diffs = [c - b for b, c in zip(base, cand, strict=True)]
    diff = sum(diffs) / n
    low, high = paired_bootstrap_ci(diffs, resamples=resamples, seed=seed)
    decision = "better" if low > margin else "worse" if high < -margin else "inconclusive"
    sd_diff = math.sqrt(sum((d - diff) ** 2 for d in diffs) / (n - 1))
    result: dict[str, object] = {
        "n": n,
        "binary": all(s in (0.0, 1.0) for s in base + cand),
        "mean_baseline": sum(base) / n,
        "mean_candidate": sum(cand) / n,
        "diff": diff,
        "diff_ci": [low, high],
        "decision": decision,
        "mde": minimum_detectable_effect(n, sd_diff),
        "mcnemar_p": None,
        "discordant": None,
        "wilson_baseline": None,
        "wilson_candidate": None,
        "bayes_diff": None,
        "bayes_diff_ci": None,
        "p_candidate_better": None,
    }
    if result["binary"]:
        baseline_only = sum(1 for b, c in zip(base, cand, strict=True) if b == 1.0 and c == 0.0)
        candidate_only = sum(1 for b, c in zip(base, cand, strict=True) if b == 0.0 and c == 1.0)
        result["mcnemar_p"] = mcnemar_exact(baseline_only, candidate_only)
        result["discordant"] = baseline_only + candidate_only
        result["wilson_baseline"] = list(wilson_interval(int(sum(base)), n))
        result["wilson_candidate"] = list(wilson_interval(int(sum(cand)), n))
        both = sum(1 for b, c in zip(base, cand, strict=True) if b == 1.0 and c == 1.0)
        mean, ci, p_better = bayes_paired(
            both=both,
            only_baseline=baseline_only,
            only_candidate=candidate_only,
            neither=n - both - result["discordant"],
        )
        result["bayes_diff"], result["bayes_diff_ci"], result["p_candidate_better"] = (
            mean,
            list(ci),
            p_better,
        )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evalstats.compare",
        description="Compare a candidate run with a baseline run on the same items.",
    )
    parser.add_argument("baseline", type=Path, help="JSONL run file of the baseline")
    parser.add_argument("candidate", type=Path, help="JSONL run file of the candidate")
    parser.add_argument(
        "--margin", type=float, default=0.0, help="smallest gain that counts as better"
    )
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    args = parser.parse_args(argv)
    result = compare_runs(
        load_scores(args.baseline), load_scores(args.candidate), margin=args.margin, seed=args.seed
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
