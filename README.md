# evalstats: is the difference more than noise?

![How many eval items a one-point gain needs](assets/card.png)

When two models score 69.7 and 72.3 on 300 items, is the new one better? One item moves a score by 0.33 points, and whether 2.7 points is a difference depends on how many items the two models answer differently. This package compares two runs on the same items per item (paired), following the approach in [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640). It uses only the standard library.

I wrote it to stop shipping model changes on noise while building [Kalorad](https://kalorad.app), a Ukrainian-first LLM project.

## Quick start

```bash
pip install -r requirements.txt      # only for the tests and the chart; evalstats itself has no dependencies
python -m evalstats.compare examples/baseline.jsonl examples/candidate.jsonl
python -m evalstats.plot             # redraws assets/how_many_items.png
scripts/check                        # ruff and the tests
```

A run file is JSONL, one object per item: `{"id": "...", "score": 0.0}`. Scores are 0/1 for pass or fail, or any number.

## What it reports

```bash
python -m evalstats.compare baseline.jsonl candidate.jsonl --margin 0.0
```

| Key | Meaning |
|---|---|
| `diff`, `diff_ci` | mean of candidate minus baseline per item, and its 95% paired bootstrap interval |
| `decision` | `better` if the lower end of `diff_ci` is above `margin`, `worse` if the upper end is below `-margin`, else `inconclusive` |
| `mde` | smallest difference this many items can detect with 95% confidence and 80% power, given how much the two runs disagree |
| `mcnemar_p`, `discordant` | exact McNemar p-value and the number of items the runs disagree on (0/1 scores only) |
| `wilson_baseline`, `wilson_candidate` | Wilson 95% intervals of each accuracy (0/1 scores only) |
| `bayes_diff`, `bayes_diff_ci`, `p_candidate_better` | posterior mean gain, its 95% credible interval and the probability that the candidate is better, from a uniform Dirichlet prior on the four paired outcomes (0/1 scores only) |

## Worked example

[`examples/`](examples) holds two synthetic runs on 300 items: the candidate fixes 20 items the baseline got wrong and breaks 12 it got right. The comparison above prints `diff` 0.027 with `diff_ci` [-0.010, 0.063], `decision` `inconclusive`, `mcnemar_p` 0.22 on 32 discordant items and `mde` 0.053. The candidate looks 2.7 points better, but 300 items with this much disagreement can only resolve differences of about 5 points.

## Small sets: use the Bayesian numbers

Bowyer, Aitchison and Ivanova ([ICML 2025](https://arxiv.org/abs/2503.01747)) show that intervals built on the normal approximation are too narrow below a few hundred items. The paired bootstrap has its own failure there: on ten items where the candidate fixed three and broke none, every resample shows a gain, so its interval is [0.0, 0.6] and can never admit that the candidate might be worse. The Bayesian interval is [−0.07, +0.51], with a 94% probability that the candidate is better. On the 300-item example above the two agree: [−0.010, +0.063] against [−0.011, +0.065], with a 92% probability. Below a few hundred items, read `bayes_diff_ci` and `p_candidate_better`.

## How many items?

![Smallest detectable difference by eval size](assets/how_many_items.png)

Smallest accuracy difference, in points, that a paired test detects with 95% confidence and 80% power, by the share of items on which the two runs disagree:

| Items | 5% disagree | 10% | 20% |
|---|---|---|---|
| 100 | 6.3 | 8.9 | 12.5 |
| 300 | 3.6 | 5.1 | 7.2 |
| 1000 | 2.0 | 2.8 | 4.0 |
| 3000 | 1.1 | 1.6 | 2.3 |
| 10000 | 0.6 | 0.9 | 1.3 |

These numbers use the normal approximation, so on small sets they are optimistic. To detect a one-point gain you need about 3,900 items if 5% of the answers differ, 7,800 if 10% differ and 15,700 if 20% differ (`required_n` in [`evalstats/stats.py`](evalstats/stats.py)). On a few hundred items, a release decision based on a gain of a point or two is a coin flip.

## License

Apache-2.0, see [LICENSE](LICENSE).
