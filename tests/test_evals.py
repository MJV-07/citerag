import json

import pytest

from citerag.cli import main
from citerag.evals import (
    check_thresholds,
    flatten_metrics,
    load_golden,
    retrieval_metrics,
    run_eval,
)
from citerag.llm import FakeLLM


def test_golden_file_is_valid_and_references_real_docs(golden_path, corpus_dir):
    cases = load_golden(golden_path)
    doc_ids = {p.stem for p in corpus_dir.glob("*.md")}
    assert len(cases) >= 15
    assert any(not c.answerable for c in cases)
    for case in cases:
        assert set(case.gold_docs) <= doc_ids


def test_load_golden_rejects_bad_input(tmp_path):
    bad_json = tmp_path / "a.jsonl"
    bad_json.write_text("{not json}\n")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_golden(bad_json)

    missing = tmp_path / "b.jsonl"
    missing.write_text('{"id": "x"}\n')
    with pytest.raises(ValueError, match="missing field"):
        load_golden(missing)

    no_gold = tmp_path / "c.jsonl"
    no_gold.write_text('{"id": "x", "question": "q"}\n')
    with pytest.raises(ValueError, match="gold_docs"):
        load_golden(no_gold)

    empty = tmp_path / "d.jsonl"
    empty.write_text("# only a comment\n")
    with pytest.raises(ValueError, match="no cases"):
        load_golden(empty)


def test_retrieval_metrics_on_known_cases(index, golden_path):
    cases = load_golden(golden_path)
    m = retrieval_metrics(index, cases, mode="hybrid", k=3)
    assert m["recall_at_k"] > 0.9 and m["mrr"] > 0.9


def test_full_eval_passes_the_regression_gate(corpus_dir, golden_path, thresholds_path):
    report = run_eval(corpus_dir, golden_path, FakeLLM())
    thresholds = json.loads(thresholds_path.read_text())
    assert check_thresholds(report, thresholds) == []
    assert set(report["retrieval"]) == {"hybrid", "bm25", "dense"}


def test_check_thresholds_reports_regressions_and_unknown_metrics(corpus_dir, golden_path):
    report = run_eval(corpus_dir, golden_path, FakeLLM())
    metrics = flatten_metrics(report)
    failures = check_thresholds(report, {"hybrid_mrr": 1.1, "not_a_metric": 0.5, "support_rate": 0.0})
    assert len(failures) == 2
    assert any("hybrid_mrr" in f for f in failures)
    assert any("unknown metric" in f for f in failures)
    assert metrics["support_rate"] >= 0.0


def test_cli_eval_exit_codes(tmp_path, capsys):
    ok = main(["eval", "--corpus", "data/corpus", "--golden", "evals/golden.jsonl",
               "--thresholds", "evals/thresholds.json", "--llm", "fake"])
    assert ok == 0
    strict = tmp_path / "strict.json"
    strict.write_text('{"abstain_accuracy": 1.0}')
    fail = main(["eval", "--corpus", "data/corpus", "--golden", "evals/golden.jsonl",
                 "--thresholds", str(strict), "--llm", "fake"])
    assert fail == 1
    assert "REGRESSION GATE FAILED" in capsys.readouterr().err


def test_cli_reports_errors_without_traceback(capsys):
    assert main(["ask", "anything", "--corpus", "does/not/exist", "--llm", "fake"]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_ask_prints_answer_and_sources(capsys):
    assert main(["ask", "Which encryption is used for data at rest?", "--corpus", "data/corpus", "--llm", "fake"]) == 0
    out = capsys.readouterr().out
    assert "AES-256" in out and "security" in out
