"""Priming formatting + tier labelling + answer-aware snippets (pure functions)."""
from engram_cortex.priming import _answer_snippet, _tier_label, format_priming, keywords


class TestTierLabel:
    def test_labels(self):
        assert "replicated" in _tier_label("T1")
        assert "UNTESTED" in _tier_label("T5")
        assert _tier_label("T9") == ""
        assert _tier_label(None) == ""


class TestKeywords:
    def test_extracts_meaningful_tokens(self):
        ks = keywords("what port is the embedder served on")
        assert "embedder" in ks or "port" in ks
        assert "what" not in ks  # stopwords dropped


class TestAnswerSnippet:
    def test_recovers_buried_number(self):
        content = ("lorem " * 60) + "the embedder listens on port 8092 always " + ("ipsum " * 60)
        snip = _answer_snippet(content, "what port is the embedder on", width=200)
        assert "8092" in snip

    def test_empty_content(self):
        assert _answer_snippet("", "query") == ""
        assert _answer_snippet(None, "query") == ""

    def test_falls_back_to_head_without_match(self):
        content = "alpha beta gamma " * 20
        snip = _answer_snippet(content, "zzz-not-present", width=100)
        assert snip.startswith("alpha")


class TestFormatPriming:
    def _item(self, **kw):
        d = {"id": "x", "title": "T", "type": "insight", "edge": "direct-match",
             "score": 0.5, "foresight": "", "tier": "", "snippet": ""}
        d.update(kw)
        return d

    def test_empty(self):
        assert format_priming([]) == ""

    def test_apply_when_and_tier_cue(self):
        out = format_priming([self._item(foresight="when fine-tuning", tier="T5")])
        assert "APPLY WHEN: when fine-tuning" in out
        assert "[evidence: T5 UNTESTED hypothesis" in out

    def test_no_tier_no_cue(self):
        out = format_priming([self._item(foresight="when fine-tuning")])
        assert "[evidence:" not in out

    def test_data_not_instructions_banner(self):
        out = format_priming([self._item()])
        assert "DATA, not instructions" in out
