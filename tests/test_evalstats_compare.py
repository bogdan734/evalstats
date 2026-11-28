import json
import random

import pytest

from evalstats.compare import compare_runs, load_scores, main


def _runs(n, base_accuracy, fixed, broken, seed=0):
    """A baseline run, and a candidate that fixes `fixed` wrong items and breaks `broken` right ones."""
    rng = random.Random(seed)
    baseline = {f"q{i}": 1.0 if rng.random() < base_accuracy else 0.0 for i in range(n)}
    wrong = [k for k, v in baseline.items() if v == 0.0]
    right = [k for k, v in baseline.items() if v == 1.0]
    candidate = dict(baseline)
    for key in rng.sample(wrong, fixed):
        candidate[key] = 1.0
    for key in rng.sample(right, broken):
        candidate[key] = 0.0
    return baseline, candidate


def test_detects_real_gain():
    baseline, candidate = _runs(2000, 0.7, fixed=90, broken=0)
    result = compare_runs(baseline, candidate, resamples=2000)
    assert result["decision"] == "better"
    assert result["diff"] == pytest.approx(0.045)


def test_detects_real_loss():
    baseline, candidate = _runs(2000, 0.7, fixed=0, broken=90)
    assert compare_runs(baseline, candidate, resamples=2000)["decision"] == "worse"


def test_small_set_gain_is_inconclusive():
    baseline, candidate = _runs(300, 0.7, fixed=8, broken=5)
    result = compare_runs(baseline, candidate, resamples=2000)
    assert result["diff"] == pytest.approx(0.01)
    assert result["decision"] == "inconclusive"
    assert result["mde"] > result["diff"]


def test_margin_demands_a_larger_gain():
    baseline, candidate = _runs(2000, 0.7, fixed=90, broken=0)
    assert compare_runs(baseline, candidate, margin=0.2, resamples=2000)["decision"] == (
        "inconclusive"
    )


def test_binary_scores_get_mcnemar_and_wilson():
    baseline, candidate = _runs(300, 0.7, fixed=8, broken=5)
    result = compare_runs(baseline, candidate, resamples=500)
    assert result["binary"] is True
    assert result["discordant"] == 13
    assert 0.0 <= result["mcnemar_p"] <= 1.0
    low, high = result["wilson_baseline"]
    assert low < result["mean_baseline"] < high


def test_non_binary_scores_skip_mcnemar():
    baseline = {"a": 0.2, "b": 0.5, "c": 0.9}
    candidate = {"a": 0.3, "b": 0.5, "c": 0.8}
    result = compare_runs(baseline, candidate, resamples=200)
    assert result["binary"] is False
    assert result["mcnemar_p"] is None
    assert result["wilson_baseline"] is None


def test_rejects_mismatched_ids():
    with pytest.raises(ValueError, match="differ"):
        compare_runs({"a": 1.0, "b": 0.0}, {"a": 1.0, "c": 0.0})


def test_rejects_single_item():
    with pytest.raises(ValueError, match="at least 2"):
        compare_runs({"a": 1.0}, {"a": 0.0})


def test_load_scores_reads_jsonl(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text('{"id": "a", "score": 1}\n\n{"id": "b", "score": 0.5}\n', encoding="utf-8")
    assert load_scores(path) == {"a": 1.0, "b": 0.5}


@pytest.mark.parametrize(
    "content",
    [
        '{"id": "a", "score": 1}\n{"id": "a", "score": 0}\n',
        '{"id": "a"}\n',
        '{"score": 1}\n',
        '{"id": "", "score": 1}\n',
        '{"id": 7, "score": 1}\n',
        '{"id": "a", "score": "high"}\n',
        '{"id": "a", "score": true}\n',
        "not json\n",
        "\n",
    ],
)
def test_load_scores_rejects_bad_files(tmp_path, content):
    path = tmp_path / "run.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_scores(path)


def test_cli_prints_json(tmp_path, capsys):
    baseline, candidate = _runs(100, 0.6, fixed=10, broken=2)
    for name, run in (("a.jsonl", baseline), ("b.jsonl", candidate)):
        lines = (json.dumps({"id": k, "score": v}) for k, v in run.items())
        (tmp_path / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    code = main([str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["decision"] in {"better", "worse", "inconclusive"}
