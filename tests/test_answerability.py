"""Unit tests for the answerability flywheel (queue + probe pure logic).

No graph, no LLM. Run: python -m pytest tests/ -q
"""
from __future__ import annotations

import json

from engram_cortex import answerability as AB
from engram_cortex import answerability_probe as P


# ---------------------------------------------------------------------------
# queue

def test_enqueue_roundtrip(tmp_path, monkeypatch):
    q = tmp_path / "q.jsonl"
    monkeypatch.setenv("ENGRAM_ANSWERABILITY_QUEUE", str(q))
    assert AB.enqueue("m1", memory_type="insight") is True
    assert AB.enqueue("m2") is True
    assert AB.enqueue("m1") is True            # dup lines allowed in queue
    assert AB.read_queue() == ["m1", "m2"]     # deduped, ordered
    first = json.loads(q.read_text().splitlines()[0])
    assert first["memory_id"] == "m1" and first["memory_type"] == "insight"


def test_enqueue_never_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("ENGRAM_ANSWERABILITY_QUEUE",
                       "/proc/definitely/not/writable/q.jsonl")
    assert AB.enqueue("mx") is False           # fail-silent
    assert AB.enqueue("") is False


def test_enqueue_disabled_by_env(tmp_path, monkeypatch):
    q = tmp_path / "q.jsonl"
    monkeypatch.setenv("ENGRAM_ANSWERABILITY_QUEUE", str(q))
    monkeypatch.setenv("ENGRAM_ANSWERABILITY", "0")
    assert AB.enqueue("m1") is False
    assert not q.exists()


def test_read_queue_missing_file_and_garbage(tmp_path):
    assert AB.read_queue(str(tmp_path / "nope.jsonl")) == []
    f = tmp_path / "q.jsonl"
    f.write_text('not json\n\n{"memory_id": "ok"}\n{"no_id": 1}\n')
    assert AB.read_queue(str(f)) == ["ok"]


def test_read_cache_ids_skips_error_rows(tmp_path, monkeypatch):
    c = tmp_path / "c.jsonl"
    c.write_text('{"memory_id": "a"}\n{"memory_id": "b", "error": "timeout"}\n')
    monkeypatch.setenv("ENGRAM_ANSWERABILITY_CACHE", str(c))
    assert AB.read_cache_ids() == {"a"}        # errored 'b' is re-probed


# ---------------------------------------------------------------------------
# prompts / parsing

def test_recon_prompt_never_carries_gold_text():
    gold = "Spike 002: single_hop 37.3 to 71.2 with the fine-tuned 8B embedder."
    p = P.recon_prompt("spike ubatch embedder")
    assert "ubatch" in p
    for word in ("37.3", "71.2", "Spike 002:"):
        assert word not in p


def test_judge_prompt_bounds_inputs():
    p = P.judge_prompt("q", "9" * 9000, "r")
    assert p.count("9") == P.GOLD_EXCERPT_CHARS


def test_parse_question_strips_decoration_and_falls_back():
    assert P.parse_question('"What serves :8082?"', "fb") == "What serves :8082?"
    assert P.parse_question("Question: Where is George?", "fb") == "Where is George?"
    assert P.parse_question("", "the record preview") == "the record preview"
    assert P.parse_question("   \n ", "fb") == "fb"


def test_parse_question_skips_task_restatement_lines():
    # thinking models may restate the task before/around the question
    text = ("Write a question 6-12 words, natural, answerable from record, "
            "pointing at key facts.\nWhich timer was disabled on 2026-12-21?")
    assert P.parse_question(text, "fb") == "Which timer was disabled on 2026-12-21?"
    # restatement + question embedded mid-line, no clean line break
    text2 = "Let me consider the record. Why did the ubatch cap break embedding calls?"
    assert P.parse_question(text2, "fb").endswith("embedding calls?")
    # no question mark anywhere: falls back to first candidate line
    assert P.parse_question("Paris is the capital of France", "fb") == \
        "Paris is the capital of France"


def test_is_noanswer_strict():
    assert P.is_noanswer("NOANSWER")
    assert P.is_noanswer("  noanswer.")
    assert not P.is_noanswer("NOANSWER is not the answer; the record says X")


def test_parse_judge_variants():
    assert P.parse_judge("MATCH\nreason") == "MATCH"
    assert P.parse_judge("**NO_MATCH** — generic guess.") == "NO_MATCH"
    assert P.parse_judge("no match") == "NO_MATCH"
    assert P.parse_judge("Not a match — topic overlap only.") == "NO_MATCH"
    assert P.parse_judge("I could not decide") is None
    assert P.parse_judge("") is None


def test_decide_matrix():
    assert P.decide("NOANSWER", None, None) == (True, "noanswer")
    assert P.decide("guess", "MATCH", None) == (False, "match")
    assert P.decide("guess", "NO_MATCH", None) == (True, "no_match")
    assert P.decide("guess", None, None) == (True, "unparseable_kept")
    assert P.decide("", None, "connection refused") == (True, "error_kept")
    assert P.decide("guess", "MATCH", "timeout")[0] is True   # error outranks drop


# ---------------------------------------------------------------------------
# classification

def test_classify_matrix():
    assert P.classify({"error": "boom"}, 10) == "error"
    assert P.classify({"keep": False}, 10) == "generic"
    assert P.classify({"keep": True, "recovery_rank": 3}, 10) == "good"
    assert P.classify({"keep": True, "recovery_rank": None}, 10) == "unfindable"
    assert P.classify({"keep": True, "recovery_rank": 15}, 10) == "unfindable"
    assert P.classify({"keep": False, "recovery_rank": None}, 10) == "generic"


def test_summarize_counts_and_median():
    rows = [
        {"keep": True, "recovery_rank": 1},
        {"keep": True, "recovery_rank": 3},
        {"keep": True, "recovery_rank": 9},
        {"keep": True, "recovery_rank": 40},
        {"keep": False, "recovery_rank": 2},
        {"error": "x"},
    ]
    s = P.summarize(rows, 10)
    assert s["n"] == 6
    assert s["by_status"] == {"good": 3, "unfindable": 1, "generic": 1, "error": 1}
    assert s["median_rank_of_good"] == 3
