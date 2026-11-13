"""
The review pipeline must stay runnable, unchanged.

WHY. Every archived run — all 17 in data/auto_annotated_clean and
data/auto_annotated_clean_multi_run — was produced by the review pipeline:
Annotator -> Critic reviews -> Adjudicator. Those runs are also on models the
provider has since withdrawn (Kimi-K2.7-Code and DeepSeek-V4-Flash-0731 both
403 now), so the only way to compare the review design against the blind-pair
design on equal footing is to RE-RUN the review design on current models. That
is impossible if adding the new design quietly altered the old one.

So the blind-pair work is additive by rule: new prompts are siblings, never
rewrites. In particular _adjudicator_system_msg is NOT modified for the
blind-pair input shape — that gets its own function — because the review
pipeline's Adjudicator prompt is written around a Critic review with
"disagreements" and "missing_annotations" lists, and editing it in place would
silently change what the archived design does.

These hashes were taken from the prompts as committed and verified identical to
`git show HEAD:...prompts.py` at the time the blind-pair work began.

IF A HASH FAILS HERE, a review-path prompt changed. That is a result-affecting
change, not a cleanup: it makes new review-mode runs incomparable to the
archived ones. Decide deliberately and re-pin with a note saying why — do not
update the constant to make the test pass.

    pytest src/multi_agent_annotation/tests/test_review_pipeline_frozen.py -v
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

_PKG = Path(__file__).resolve().parent.parent
for _p in (_PKG, _PKG.parents[1]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import prompts as P  # noqa: E402

RT = ["HAS_PROPERTY", "HAS_ROLE", "LOCATED_IN"]
GL, ES, RS = "GUIDELINE", "ENTITY SCHEMA", {}

# RE-PINNED 2026-11-12 (Anisia): the "Relations have NO entity-type
# restrictions" rule was rewritten in place — relation arguments must fit the
# relation's definition and the relation guideline, never re-type to fit.
# Decided that archived review runs will not be reproduced, so review-mode runs
# from here on are NOT comparable to the 17 archived ones. The adjudicator
# prompts never had the rule and keep their hashes.
#
# RE-PINNED 2026-11-13 (Anisia): the relation_search and list_relation_types
# tools were removed. The relation guideline in the prompt lists every relation
# with its definition, so the prompts now only point to it. Cold-start prompts
# (no relation guideline) keep the name list but lose the tool lines. All eight
# prompts changed. Same day: the relation list is closed — only names
# defined in the relation guideline; if none fits, no relation. Cold-start
# prompts now also get the relation guideline and no separate name list.
#
# RE-PINNED 2026-11-13 (Anisia): guideline_search removed from the MoBiKo
# prompts — every role gets the decision table, the entity guideline and the
# relation guideline in full. The mandatory/optional annotator variants are
# now the same prompt, so they are one entry.
#
# RE-PINNED 2026-11-13 (Anisia, prompt review A): schema_lookup dropped; no
# "exploratory relation set" rule; CONCEPT rule aligned with the guidelines;
# type-spelling rule; Numbers/Verbs/Pronouns apply to undisputed spans; the
# guideline headings now come from the pipeline; cold-start note limited to
# the entity scaffold.
#
# RE-PINNED 2026-11-13 (Anisia): entity types are written with underscores
# everywhere (BIOTIC_PROPERTY), like relation names.
# RE-PINNED 2026-11-13 (Anisia, prompt review B 8-10): adjectives and ordinals
# are their own spans linked by HAS_PROPERTY unless a fixed term; ordinals are
# QUANTITATIVE_PROPERTY, no longer dropped; coordinations always unrolled.
# RE-PINNED 2026-11-13 (Anisia, prompt review C16): the opt-in flags
# (relation_properties, split_counts, entity_ids, no_verb_entities,
# pronoun_anchors) are removed; the rules are always on. These hashes equal the
# old prompts rendered with all five flags on, i.e. what the pipeline already sent.
# RE-PINNED 2026-11-13 (Anisia): lookup_precedent removed from the MoBiKo
# Critic prompts (the old render here had precedent_memory=True by default).
GOLDEN = {
    "annotator_pipeline":           "494df6903be9d408",
    "critic":                       "cf5f57311dcac47b",
    "critic_strict":                "21a031ba11ab12ec",
    "adjudicator":                  "50ae589864510b51",
    "annotator_coldstart":          "aa8bc5632d534eab",
    "critic_coldstart":             "8e42e9dc01da1f05",
    "adjudicator_coldstart":        "92c1d1a592a91361",
}

RENDER = {
    "annotator_pipeline": lambda: P._annotator_system_msg(GL, ES, RS),
    "critic": lambda: P._critic_system_msg(GL, ES, RS),
    "critic_strict": lambda: P._critic_system_msg_strict(GL, ES, RS),
    "adjudicator": lambda: P._adjudicator_system_msg(GL, ES, RS),
    "annotator_coldstart": lambda: P._annotator_system_msg_coldstart(
        GL, ES, RS),
    "critic_coldstart": lambda: P._critic_system_msg_coldstart(
        GL, ES, RS),
    "adjudicator_coldstart": lambda: P._adjudicator_system_msg_coldstart(
        GL, ES, RS),
}


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_review_path_prompt_is_unchanged(name):
    got = hashlib.sha256(RENDER[name]().encode()).hexdigest()[:16]
    assert got == GOLDEN[name], (
        f"{name} changed ({GOLDEN[name]} -> {got}). The review pipeline is the "
        f"design all 17 archived runs used and the baseline the blind-pair "
        f"design is compared against; changing its prompt makes new review-mode "
        f"runs incomparable to those. Re-pin deliberately, with a reason.")


def test_every_review_prompt_is_covered():
    """A prompt function added to the review path without a hash here would be
    unprotected, which is how the freeze quietly stops being a freeze."""
    assert set(GOLDEN) == set(RENDER)
    expected = {
        "_annotator_system_msg", "_critic_system_msg", "_critic_system_msg_strict",
        "_adjudicator_system_msg", "_annotator_system_msg_coldstart",
        "_critic_system_msg_coldstart", "_adjudicator_system_msg_coldstart",
        # BLIND-PAIR ARM — exercised by test_blind_pair_prompts and
        # test_blind_adjudicator, deliberately NOT frozen: these are the new
        # design and are expected to change while it is being developed. They
        # are listed so the coverage check stays meaningful; adding a
        # REVIEW-path prompt without a golden hash still fails.
        "_annotator_system_msg_solo",
        "_adjudicator_system_msg_blind",
    }
    actual = {n for n in dir(P)
              if n.startswith("_") and "system_msg" in n and callable(getattr(P, n))}
    assert actual == expected, (
        f"prompt functions changed: added {actual - expected}, "
        f"removed {expected - actual}. A new review-path prompt needs a golden "
        f"hash above.")


# ── the review pipeline's deference wording is part of what is frozen ───────

def test_review_revision_message_is_unchanged():
    """_build_annotator_revision_msg is what tells the Annotator the Critic "is
    usually right" and that conceding "should be your default". That wording is
    a property of the design being measured, so it is frozen too — the
    blind-pair contrast is meaningless if the baseline drifts."""
    import multi_agent_annotation_ag2 as M
    ann = ('{"entities": [], "relations": [], "uncertain_cases": [], '
           '"reasoning": "ok"}')
    msg = M.MultiAgentAnnotator._build_annotator_revision_msg(
        "A sentence.", ann, '{"disagreements": []}', None)
    got = hashlib.sha256(msg.encode()).hexdigest()[:16]
    # Re-pinned 2026-11-13: MoBiKo has no guideline_search or schema_lookup,
    # so the message points at the pasted guidelines instead.
    assert got == "f35f51b7f8bb00a8", f"review revision message changed -> {got}"
    # With guideline_search (CoNLL) the message is the archived one.
    msg_gs = M.MultiAgentAnnotator._build_annotator_revision_msg(
        "A sentence.", ann, '{"disagreements": []}', None, guideline_search=True)
    assert hashlib.sha256(msg_gs.encode()).hexdigest()[:16] == "e96a86696282160c"
