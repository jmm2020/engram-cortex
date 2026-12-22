"""Epistemic-tier classification + lifecycle protection logic."""
from engram_cortex.lifecycle import classify_tier


class TestClassifyTier:
    def test_t5_untested_markers(self):
        for c in ("this is untested and purely a guess",
                  "the idea has not yet been tested",
                  "an unproven conjecture"):
            assert classify_tier(c, "insight") == "T5", c

    def test_t1_replicated_markers(self):
        assert classify_tier("the gain was reproduced across three runs", "breakthrough") == "T1"
        assert classify_tier("results replicated across independent evals", "milestone") == "T1"

    def test_t2_explicit_ab(self):
        assert classify_tier("a controlled A/B showed the improvement", "breakthrough") == "T2"
        assert classify_tier("a blind judge scored the arms", "insight") == "T2"

    def test_t3_decision_types(self):
        assert classify_tier("we adopted the canonical port convention", "decision") == "T3"
        assert classify_tier("operational lesson learned in prod", "operational_lesson") == "T3"

    def test_t4_default_lore(self):
        assert classify_tier("a rule of thumb from experience", "insight") == "T4"
        assert classify_tier("misc note", "reflection") == "T4"

    def test_precedence_t5_over_t2(self):
        # an explicitly-untested hypothesis mentioning A/B is still T5
        assert classify_tier("untested hypothesis; we plan an A/B later", "insight") == "T5"

    def test_empty_content_safe(self):
        assert classify_tier(None, None) in ("T3", "T4")
