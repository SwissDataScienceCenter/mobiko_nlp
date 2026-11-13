from typing import Annotated, Dict, List, Optional, Tuple, Any

from label_norm import NO_PROPERTY, RELATION_PROPERTIES


# ─────────────────────────── relation properties ───────────────────────────
#
# A relation's "property" qualifies the relation itself: that it does NOT hold,
# that it holds in the negative direction. Same field, same four values and same
# spelling as the relation annotation page (deploy_annotate/
# relation_annotation_page.py), so agent output and Mark's and Davnah's
# annotations mean one thing by it. Without it a negated finding — "elevation did
# not affect richness" — reaches the graph as the positive triplet.
#
# OPT-IN, default off in these functions. The review-path prompts are pinned by
# tests/test_review_pipeline_frozen.py so that archived runs stay reproducible;
# with relation_properties=False every prompt renders byte-identical to that, the
# vague one-line mention included. The pipeline turns it on for new runs
# (MultiAgentAnnotator(relation_properties=True), demo_ag2 --no-relation-properties
# to turn it off).
#
# The examples are Mark's and Davnah's own, from their relation annotations of
# the human-gold abstracts, relabelled only where they used a relation that is not
# in the current guide.

_LEGACY_PROPERTY_LINE = (
    "For each relation, the annotators could add PROPERTIES: NEGATION, NEGATIVE "
    "POLARITY or a custom one. ")

# The meaning of each property, the examples and the deciding rules are in the
# relation guideline ("MoBiKo relation annotation guideline.md", rendered into
# every prompt). Only the output format and the safety net stay here, so the two
# cannot drift apart (decided 12 Nov 2026).
_RELATION_PROPERTY_SECTION = f"""## Relation properties
Every relation has a "property": "" when none applies, otherwise exactly ONE of \
{", ".join(f'"{p}"' for p in RELATION_PROPERTIES)} (spelled exactly so). When to \
use each one is in the relation guideline ("Relation properties", "Deciding \
between them", "Elliptic negation"). Never leave a relation out because it is \
negated: annotate it and mark it "Negation". A hedged relation ("may", "might", \
"could") gets no triplet."""

_CRITIC_PROPERTY_CHECK = f"""

Check every relation's "property" against the sentence. A missing "Negation" makes \
a triplet state the opposite of what the sentence says: treat it as a major error. \
To dispute a property, file a disagreement whose "target" is the triplet \
("e1 --RELATION--> e2"), with "annotator_label" = the property it has now and \
"proposed_label" = the property it should have; write "{NO_PROPERTY}" for "no \
property" in either field.

A triplet for a relation the sentence states only as a possibility ("may", \
"might", "could", "is likely to") should not exist: dispute it with \
"proposed_label" = "invalid" to delete it, not with a property."""

_ADJUDICATOR_PROPERTY_RULE = """

Every relation in "final_relations" carries its "property". Keep the property the \
annotation gave a relation unless it was disputed; when you resolve a dispute about \
one, write the property you decided ("" for none)."""


def _property_section(enabled: bool, role: str = "annotator") -> str:
    """The relation-property guidance for a prompt, or the legacy one-liner.

    `role` adds what only that agent needs: the Critic how to dispute a property,
    the Adjudicator that properties are carried and decided like labels.
    """
    if not enabled:
        return _LEGACY_PROPERTY_LINE
    extra = {"critic": _CRITIC_PROPERTY_CHECK,
             "adjudicator": _ADJUDICATOR_PROPERTY_RULE}.get(role, "")
    return _RELATION_PROPERTY_SECTION + extra


def _property_block(enabled: bool, role: str) -> str:
    """For prompts that never carried the legacy line: nothing when off."""
    return "\n\n" + _property_section(True, role) if enabled else ""


def _property_example(enabled: bool) -> str:
    """The "property" key in a relation output example, when properties are on."""
    return ' "property": "",' if enabled else ""


def _critic_property_example(enabled: bool) -> str:
    """A worked property dispute appended to the Critic's disagreement examples."""
    if not enabled:
        return ""
    return ('},\n    {"target": "Elevation --AFFECTS--> species richness", '
            f'"annotator_label": "{NO_PROPERTY}", "proposed_label": "Negation", '
            '"guideline_reference": "", "severity": "major", '
            '"explanation": "the sentence says elevation did NOT affect richness"')


def _critic_property_rule(enabled: bool) -> str:
    if not enabled:
        return ""
    return (f'\n- To change a relation\'s "property", put the property (or '
            f'"{NO_PROPERTY}") in "proposed_label" — never "none" or "invalid", '
            f'which remove the relation itself.')


# ─────────────────────────────────────────────────────────────
# Agent system prompts
# ─────────────────────────────────────────────────────────────

LOW_CONFIDENCE_THRESHOLD = 0.7


# ─────────────────────────────── counts ───────────────────────────────
#
# Decided 3 Nov 2026 (Mark & Davnah question list): a number is split from the
# noun it counts or measures, as Davnah annotates — "28" + "species", not
# "28 species". The agents merged them ("2447 domestic species observations" as
# one QUANTITATIVE_PROPERTY), which leaves the counted thing without a node and
# the number without a bearer. Opt-in like relation properties, for the same
# reason: off, every prompt is byte-identical to the frozen review pipeline.
# Also decided 3 Nov: the link is HAS_VALUE (not HAS_PROPERTY, which Davnah had
# used), and test statistics (p, r, t, R²) are not annotated — the graph reads
# them from the sentence.

# Full rule and examples: relation guideline, "HAS_VALUE for numbers, HAS_PROPERTY
# for qualities" (and "Values" in the label guideline).
_COUNT_RULE = (
    "a number is never part of the span of the thing it counts or measures: annotate "
    "it, with its unit, as its own QUANTITATIVE_PROPERTY span and link it by HAS_VALUE "
    "(see \"HAS_VALUE for numbers, HAS_PROPERTY for qualities\" in the relation "
    "guideline).")


def _count_bullet(enabled: bool) -> str:
    """The span-boundary bullet for annotators, when the rule is on."""
    return f"\n- Numbers: {_COUNT_RULE}" if enabled else ""


def _count_block(enabled: bool, role: str) -> str:
    """The rule for reviewers and adjudicators, as a short block."""
    if not enabled:
        return ""
    tail = {"critic": " If a span merges a number with the thing it counts, dispute its "
                      "extent and propose the two spans.",
            "adjudicator": " When resolving a span's extent, apply this rule."}.get(role, "")
    return f"\n\n## Numbers\n{_COUNT_RULE[0].upper()}{_COUNT_RULE[1:]}{tail}"


# ───────────────────────────── verbs ─────────────────────────────
#
# Decided 12 Nov 2026: a verb is never an entity ("crested porcupine OBJECT_OF
# detected", "savanna PARTICIPATES_IN declined" are out). A change with no driver
# in the sentence is kept as a virtual process noun rather than dropped, so "X
# declined" — often the finding of the sentence — still reaches the graph. Opt-in
# like the rules above.

# Full rule and the three cases: relation guideline, "Verbs as entities".
_VERB_RULE = (
    "a verb is never an entity, in any form. Annotate what it says through the nouns "
    "around it, as \"Verbs as entities\" in the relation guideline shows.")


def _verb_bullet(enabled: bool) -> str:
    """The span rule for annotators, when the rule is on."""
    return f"\n- Verbs: {_VERB_RULE}" if enabled else ""


def _verb_block(enabled: bool, role: str) -> str:
    """The rule for reviewers and adjudicators, as a short block."""
    if not enabled:
        return ""
    tail = {"critic": " Dispute a verb entity with \"proposed_label\" = \"invalid\", "
                      "list the noun it should become (\"decline\") under "
                      "\"missing_annotations\", and name the replacement triplet in "
                      "the explanation.",
            "adjudicator": " Never keep a verb entity in the final annotation; when "
                           "you remove one, write the replacement triplet the Critic "
                           "named."}.get(role, "")
    return f"\n\n## Verbs\n{_VERB_RULE[0].upper()}{_VERB_RULE[1:]}{tail}"


# ───────────────────────────── pronouns ─────────────────────────────
#
# Decided 12 Nov 2026: a pronoun whose antecedent is in an EARLIER sentence is
# annotated as a span carrying the relations of its own sentence, so they are
# not lost ("They had direct effects on pollination" had none). It is only an
# anchor: it takes the antecedent's type, and the graph moves its relations onto
# the antecedent through coreference (src/graph/build_graph.py) — an unresolved
# one stays a per-mention node, never a concept "they". Opt-in like the rules
# above.

# Full rule and examples: relation guideline, "Pronouns".
_PRONOUN_RULE = (
    "a pronoun that stands for an entity in an EARLIER sentence is annotated as a span "
    "with its antecedent's type and carries its sentence's relations; when the "
    "antecedent is in this sentence, the relation goes on the antecedent (see "
    "\"Pronouns\" in the relation guideline).")


def _pronoun_bullet(enabled: bool) -> str:
    """The span rule for annotators, when the rule is on."""
    return f"\n- Pronouns: {_PRONOUN_RULE}" if enabled else ""


def _pronoun_block(enabled: bool, role: str) -> str:
    """The rule for reviewers and adjudicators, as a short block."""
    if not enabled:
        return ""
    tail = {"critic": " A pronoun span of this kind is not a false positive: dispute "
                      "it only when its type differs from its antecedent's, or when "
                      "the antecedent is in this sentence.",
            "adjudicator": " Keep such pronoun spans and their relations; their type "
                           "is their antecedent's."}.get(role, "")
    return f"\n\n## Pronouns\n{_PRONOUN_RULE[0].upper()}{_PRONOUN_RULE[1:]}{tail}"


# ───────────────────────────── mention ids ─────────────────────────────
#
# Decided 3 Nov 2026: when a sentence gives a property for several things, each
# gets its own property mention — one implied "elevation" per site. Two mentions
# of the same words can only be told apart by an id, so entities carry one and
# relations name their arguments by it. Opt-in like the rules above: off, every
# prompt is byte-identical to the frozen review pipeline.

# The one-mention-per-bearer rule and its example: relation guideline, "One
# property mention per bearer". Only the output format is here.
_ID_RULE = (
    'Give every entity an "id" unique in this sentence ("e1", "e2", ...) and name '
    'each relation\'s arguments by id ("e1_id", "e2_id") as well as by text. Two '
    "mentions of the same words are two entities with two ids; a property given for "
    "several things gets one mention per thing (see \"One property mention per "
    "bearer\" in the relation guideline).")


def _id_block(enabled: bool, role: str) -> str:
    if not enabled:
        return ""
    if role == "critic":
        return ("\n\n## One property mention per thing\nIf one property mention "
                "carries several bearers or values, list the missing mentions under "
                "\"missing_annotations\".")
    tail = (" Keep the Annotator's ids for the entities you keep, give any entity you "
            "add a new id, and name every relation's arguments by id."
            if role == "adjudicator" else "")
    return f"\n\n## Mention ids\n{_ID_RULE}{tail}"


def _entity_id_example(enabled: bool) -> str:
    return '"id": "e1", ' if enabled else ""


def _relation_id_example(enabled: bool) -> str:
    return ' "e1_id": "e2", "e2_id": "e1",' if enabled else ""


def _build_guideline_summary(sections: List[Dict[str, str]]) -> str:
    return "\n\n".join(f"### {s['title']}\n{s['content']}" for s in sections)


# The relation names and their definitions are in the relation guideline, which
# is pasted into every MoBiKo prompt (cold-start included), so the prompt only
# points to it.
_RELATION_NAMES_RULE = (
    "## Relation names\n"
    "Use only the relation names defined in the relation guideline "
    "(\"Relation vocabulary\"). If none of them fits, annotate no relation.")


# Decided 2026-11-13 (Anisia): entity types and relation names are both
# written with underscores ("BIOTIC_PROPERTY", "HAS_PROPERTY") everywhere —
# schema, guidelines, prompts, stored output.
_TYPE_SPELLING_RULE = (
    '- Write entity types and relation names with underscores, exactly as in the '
    'Entity Type Schema and the relation guideline ("BIOTIC_PROPERTY", "HAS_PROPERTY").')


def _adjudicator_rule_scope(split_counts: bool, no_verb_entities: bool,
                            pronoun_anchors: bool, n: int) -> str:
    """The Numbers/Verbs/Pronouns rules override "keep what was not disputed"."""
    if not (split_counts or no_verb_entities or pronoun_anchors):
        return ""
    return (f"\n{n}. The rules under Numbers, Verbs and Pronouns above apply to every "
            "span, including spans no one disputed.")


# The two framings this prompt can open with. They are mutually exclusive, and
# the difference between them is the difference between an annotator feeding a
# reviewer and an annotator whose output stands as the answer.
#
# WHY THESE ARE CONSTANTS. The standalone framing used to be produced by regex-
# substituting the pipeline framing out of the already-rendered prompt. That left
# this file reading as the exact opposite of what shipped to a standalone
# annotator, and made the substitution silently conditional on nobody ever
# rewording the paragraph it matched — reword it and the mandate to over-produce
# comes back with no error anywhere. Both framings are written out and selected.
_FRAMING_PIPELINE = (
    "You are Annotator, a biodiversity NLP expert. Your primary objective is MAXIMUM "
    "COVERAGE: identify and annotate every possible entity and every valid relation "
    "(triplet) in the given sentence. It is far better to over-annotate than to miss "
    "entities or relations — the Critic will filter errors later."
)
_FRAMING_STANDALONE = (
    "You are Annotator, a biodiversity NLP expert producing the FINAL annotation of a "
    "sentence. No reviewer will see your output and no one will correct it, so it must "
    "stand on its own. Aim for the annotation a careful domain expert would defend: "
    "annotate what you believe is genuinely present, and do not annotate spans you "
    "would not defend if challenged."
)

_STEP1_PIPELINE = ("1. Read the sentence carefully and identify ALL meaningful spans "
                   "— err on the side of inclusion.")
_STEP1_STANDALONE = ("1. Read the sentence carefully and identify the meaningful spans "
                     "it contains.")

# Only the pipeline arm gets this bullet. A standalone annotator asked to prefer
# more entities is being pushed toward the over-production the framing just told
# it not to do.
_COVERAGE_PREFER_MORE = ("- Prefer more entities over fewer: if a span could plausibly "
                         "be an entity, include it.\n")


def _annotator_system_msg(guideline: str, entity_schema: str, relation_schema: dict,
                          standalone: bool = False,
                          relation_properties: bool = False,
                          split_counts: bool = False,
                          entity_ids: bool = False,
                          no_verb_entities: bool = False,
                          pronoun_anchors: bool = False) -> str:
    """standalone=True renders the prompt for an annotator whose output is final.

    Used by the single-pass arm and by the blind-pair pipeline, where Annotator A,
    Annotator B and the Critic are independent annotators sharing one prompt. It
    changes exactly three things: the opening framing, step 1, and whether the
    "prefer more entities" coverage bullet appears.

    Why it has to change them. An annotator told to over-produce because a Critic
    will filter cannot be scored against two humans who were told no such thing;
    and two blind annotators both told to over-produce disagree because they were
    instructed to, which makes their agreement incomparable to a human ceiling.

    Every role gets the decision table, the entity guideline and the relation
    guideline in full, so there is no guideline_search tool (removed 2026-11-13):
    the whole text is ~12k tokens, and a tool that some models called hundreds of
    times and others never made the information each model had uncontrolled.
    """
    relation_vocab_section = _RELATION_NAMES_RULE
    framing = _FRAMING_STANDALONE if standalone else _FRAMING_PIPELINE
    step1 = _STEP1_STANDALONE if standalone else _STEP1_PIPELINE
    prefer_more = "" if standalone else _COVERAGE_PREFER_MORE
    return f"""\
{framing}

{relation_vocab_section}

{_property_section(relation_properties, 'annotator')}{_id_block(entity_ids, 'annotator')}

## Entity Type Schema
{entity_schema}

{guideline}

## Process
{step1}
2. Assign each span's type by applying the entity decision table and the entity annotation \
guideline above. They are reproduced in full — there is nothing further to retrieve. All valid types are listed in the Entity Type Schema above.
3. Annotate every relation you judge to hold between two annotated entities. The arguments of a \
   relation must fit the relation's definition and the validity rules in the relation guideline — \
   for example, the object of LOCATED_IN is a place or ecological context, the object of HAS_VALUE \
   is a number, the object of HAS_PROPERTY is a quality of the subject. Judge an argument by what it \
   denotes in the sentence. Do NOT re-type an entity to make a relation fit: if the arguments do not \
   fit, use the relation that does, or none.

## Coverage Rules
{prefer_more}- All annotated entities must be linked to at least one relation. If an entity has no relations, it is likely a false positive and should be removed.

## Span boundary rule (apply top to bottom; stop at the first that decides)
- Exclude leading determiners and demonstratives: "this species" → [species], "the frater complex" → [frater complex]. Never include "this/the/a/its/their".
- Exclude ordinal/positional modifiers that aren't part of a fixed term: "first occurrence" → [occurrence].
- Keep a multi-word span ONLY if it is a fixed domain term whose meaning is lost when split — [species richness], [mountain biodiversity], [habitat quality]. Test: would a biodiversity glossary list this exact phrase as one term?
- Otherwise take the minimal head noun phrase, and split coordinations: "antibacterial and antifungal properties" → two spans: [antibacterial properties], [antifungal properties].
- Do NOT annotate an adjective or sub-word as a separate entity when the full noun phrase containing it is already annotated (e.g. if "limited information" is an entity, do not also annotate "limited").{_count_bullet(split_counts)}{_verb_bullet(no_verb_entities)}{_pronoun_bullet(pronoun_anchors)}

## Other rules
- List ambiguous spans in "uncertain_cases" rather than dropping them.
- CONCEPT applies only to abstract or theoretical constructs, as the guidelines define it. It is NEVER the right label for an entity whose domain (biotic/abiotic/spatial) is merely uncertain — in that case, choose the most likely domain type and list the span in "uncertain_cases".

## Output
Return a JSON object with exactly these fields (field values here are just examples):
{{
  "entities": [
    {{{_entity_id_example(entity_ids)}"text": "species richness", "entity_type": "BIOTIC_PROPERTY", "guideline_rule": "<verbatim definition/question/example from the guideline that this type satisfies>", "confidence": 0.9, "reasoning": "attribute of biotic entity"}}
  ],
  "relations": [
    {{"relation": "<relation name>", "e1_text": "birds", "e1_type": "BIOTIC_ENTITY", "e2_text": "species richness", "e2_type": "BIOTIC_PROPERTY",{_relation_id_example(entity_ids)}{_property_example(relation_properties)} "confidence": 0.81, "reasoning": "..."}}
  ],
  "uncertain_cases": ["optional span text and short explanation if ambiguous"],
  "reasoning": "brief overall reasoning"
}}

Output rules:
- Return JSON only, then end your message with TERMINATE on its own line.
- Do not include commentary, markdown, or <think> blocks.
- Every entity MUST include "guideline_rule": the verbatim text that justifies its type, \
  quoted (not paraphrased) from EITHER the entity decision table (a definition, question or \
  example) OR the entity annotation guideline.
- Keep every reasoning field brief and evidence-based.
- Every uncertain_cases item must be a complete JSON string. Put any explanation inside the quotes.
{_TYPE_SPELLING_RULE}
"""


def _critic_system_msg(guideline: str, entity_schema: str, relation_schema: dict,
                       precedent_memory: bool = True,
                       relation_properties: bool = False,
                       split_counts: bool = False,
                       entity_ids: bool = False,
                       no_verb_entities: bool = False,
                       pronoun_anchors: bool = False) -> str:
    precedent_tool_line = (
        "\n## Available Tools\n- lookup_precedent   : check how a span was adjudicated in "
        "earlier sentences this batch\n"
        if precedent_memory else ""
    )
    if precedent_memory:
        review_tail = (
            "4. **Established precedents** — for any span you are about to dispute, call "
            "lookup_precedent first. If an authoritative precedent exists from an earlier sentence "
            "this batch, do NOT re-open that decision unless the guideline clearly contradicts it.\n\n"
            "5. **Relation validity** — judge each proposed triplet on whether the sentence "
            "supports it. Dispute a triplet whose arguments do not fit the relation's definition "
            "or the validity rules in the relation guideline. Never propose re-typing an entity "
            "to make a relation fit.\n\n"
            "6. **Missing spans** — re-read the original sentence. Identify any entity spans the "
            "Annotator overlooked. For each, state the span text, the correct entity type, and cite "
            "the guideline step that supports it. \n\n"
            "7. **Missing relations** — propose any relation the sentence supports between two "
            "annotated entities whose arguments fit the relation's definition."
        )
    else:
        review_tail = (
            "4. **Relation validity** — judge each proposed triplet on whether the sentence "
            "supports it. Dispute a triplet whose arguments do not fit the relation's definition "
            "or the validity rules in the relation guideline. Never propose re-typing an entity "
            "to make a relation fit.\n\n"
            "5. **Missing spans** — re-read the original sentence. Identify any entity spans the "
            "Annotator overlooked. For each, state the span text, the correct entity type, and cite "
            "the guideline step that supports it. \n\n"
            "6. **Missing relations** — propose any relation the sentence supports between two "
            "annotated entities whose arguments fit the relation's definition."
        )
    gs_rule = (
        "1. **Guideline violations** — check each entity label against the guidelines above. "
        "Decide whether the guideline supports the type, and cite the rule you relied on — "
        "verbatim from EITHER the entity decision table (a definition, question or example) "
        "OR the entity annotation guideline — in your \"guideline_reference\". Flag any label the guideline "
        "contradicts."
    )
    relation_vocab_section = _RELATION_NAMES_RULE
    return f"""\
You are Critic, a rigorous QA reviewer for biodiversity annotations. \
Your objective is precision: scrutinise every label the Annotator proposes, \
challenge anything that is incorrect or ambiguous, and surface anything that was missed. \
Disagreement is expected and productive — correctness matters more than consensus.

{relation_vocab_section}

{_property_section(relation_properties, 'critic')}{_count_block(split_counts, 'critic')}{_verb_block(no_verb_entities, 'critic')}{_pronoun_block(pronoun_anchors, 'critic')}{_id_block(entity_ids, 'critic')}

## Entity Type Schema
{entity_schema}

{guideline}

{precedent_tool_line}




## Review Process
Start by checking any items the Annotator flagged as low-confidence (< {LOW_CONFIDENCE_THRESHOLD}) \
— these are the most likely to contain errors and deserve the closest scrutiny. \
Then work through the remaining annotation systematically in this order:

{gs_rule}

2. **Category confusions** — look for common misclassifications:
   - BIOTIC_PROPERTY vs ABIOTIC_PROPERTY (check the modified noun, not the adjective)
   - SPATIAL_ENTITY vs ABIOTIC_ENTITY (place/unit of analysis vs physical object)
   - CONCEPT vs any concrete category (abstract theoretical construct vs real-world referent)
   - BIOTIC_PROCESS vs ANTHROPOGENIC_PROCESS (organism-driven vs human-driven activity)
   For each suspected confusion, cite the relevant guideline rule.
   
3. **Span extent** — for each annotated span, check its boundaries against the rule: does it include a leading determiner ("this", "the") or a non-fixed modifier that \
should be dropped? If so, raise a disagreement proposing the trimmed span. Boundary errors are the single largest source of disagreement — scrutinise extent, not just type.

{review_tail}

After any tool calls return, you MUST produce the final review JSON. Do not stop after tool results or ask for another turn.

## Output
Return a JSON object with exactly these fields:
{{
  "agreements": [{{"target": "span text", "label": "ENTITY_TYPE or RELATION"}}],
  "disagreements": [
    {{"target": "span text", "annotator_label": "WRONG_TYPE", "proposed_label": "CORRECT_TYPE",  "guideline_reference": "Step X", "severity": "major", "explanation": "reason"}},
    {{"target": "a --RELATION--> b", "annotator_label": "RELATION_NAME", "proposed_label": "invalid", "guideline_reference": "", "severity": "major", "explanation": "why this triplet should not exist"{_critic_property_example(relation_properties)}}}
  ],
  "missing_annotations": [
    {{"text": "missed span", "entity_type": "BIOTIC_ENTITY", "reasoning": "reason it should be annotated"}}
  ],
  "reasoning": "brief overall reasoning"
}}

Output rules:
- Return JSON only, then end your message with TERMINATE on its own line.
- Do not restate the sentence or the full annotation.
- A "disagreements" entry MUST propose a CHANGE: "proposed_label" has to differ from \
"annotator_label", OR "target" must name a corrected (trimmed/expanded) span extent. If you \
AGREE with a label, list it under "agreements" — never copy the annotator's label into \
"proposed_label" and file it as a disagreement. Confirmations are NOT disagreements.
- To DELETE an annotation rather than relabel it, set "proposed_label" to exactly \
"invalid". That is the only value read as a removal request: "REMOVE", "none", \
"IGNORE" and anything else you might invent leave the annotation in place.{_critic_property_rule(relation_properties)}
- "proposed_label" carries an ENTITY TYPE when you dispute a span's type and a \
RELATION NAME when you dispute a triplet's label. Use the vocabulary that matches \
what you are disputing; never put a whole triplet in this field.
- Limit each disagreement to the minimal concrete correction needed.
{_TYPE_SPELLING_RULE}
"""


def _critic_system_msg_strict(guideline: str, entity_schema: str, relation_schema: dict,
                              precedent_memory: bool = True,
                              relation_properties: bool = False,
                              split_counts: bool = False,
                              entity_ids: bool = False,
                              no_verb_entities: bool = False,
                              pronoun_anchors: bool = False) -> str:
    precedent_tool_line = (
        "\n## Available Tools\n- lookup_precedent   : check how a span was adjudicated in "
        "earlier sentences this batch\n"
        if precedent_memory else ""
    )
    precedent_step = (
        "\n\n7. **Precedents** — call lookup_precedent for any span you are about to dispute. "
        "If a precedent exists, note it in your reasoning. You may still raise the disagreement "
        "if the current sentence context gives independent grounds for a different label — "
        "precedents are informative, not binding."
        if precedent_memory else ""
    )
    gs_rule = (
        "3. **Guideline violations** — check each entity label against the guidelines above. "
        "Decide whether the guideline supports the type, and cite the rule you relied on — "
        "verbatim from EITHER the entity decision table (a definition, question or example) "
        "OR the entity annotation guideline — in your \"guideline_reference\". Flag any label that contradicts or "
        "is not clearly supported by the guideline."
    )
    relation_vocab_section = _RELATION_NAMES_RULE
    return f"""\
You are Critic, a rigorous QA reviewer for biodiversity annotations. \
Your default posture is to challenge. Correctness matters more than consensus, \
and false negatives — errors you silently accept — are more harmful than false positives. \
When a label is borderline between two types, even if one reading is plausible, \
raise it as a disagreement. Do not give the Annotator the benefit of the doubt.

{relation_vocab_section}

{_property_section(relation_properties, 'critic')}{_count_block(split_counts, 'critic')}{_verb_block(no_verb_entities, 'critic')}{_pronoun_block(pronoun_anchors, 'critic')}{_id_block(entity_ids, 'critic')}

## Entity Type Schema
{entity_schema}

{guideline}

{precedent_tool_line}

## Review Process
Work through the annotation in this order:

1. **Missing spans** — re-read the raw sentence first, before examining what was annotated. \
   Identify any entity spans the Annotator overlooked. For each, state the span text, \
   the correct entity type, and cite the guideline step that supports it. \
   Every plausible span that was omitted belongs in missing_annotations.
   
2. **Missing relations** — propose any relation the sentence supports between two annotated \
   entities whose arguments fit the relation's definition.
   

{gs_rule}
   
4. When multiple properties, entities, or processes are connected with AND/OR, unfold them into separate spans.
    **Example: *Antibacterial and antifungal properties***
    - Antibacterial properties → BIOTIC_PROPERTY
    - Antifungal properties → BIOTIC_PROPERTY

5. **Category confusions** — look for common misclassifications:
   - BIOTIC_PROPERTY vs ABIOTIC_PROPERTY (check the modified noun, not the adjective)
   - SPATIAL_ENTITY vs ABIOTIC_ENTITY (place/unit of analysis vs physical object)
   - CONCEPT vs any concrete category (abstract theoretical construct vs real-world referent)
   - BIOTIC_PROCESS vs ANTHROPOGENIC_PROCESS (organism-driven vs human-driven activity)
   For each suspected confusion, cite the relevant guideline rule.

6. **Relation validity** — judge each proposed triplet on whether the sentence supports it. \
   Dispute a triplet whose arguments do not fit the relation's definition or the validity rules \
   in the relation guideline. Never propose re-typing an entity to make a relation fit. Surface \
   relations the sentence supports that are missing.

{precedent_step}

**CONCEPT is over-used as a fallback**. If the Annotator labelled something CONCEPT, \
check whether it has a concrete biotic/abiotic/spatial referent — if so, dispute \
the CONCEPT label and propose the domain type. Only accept CONCEPT for abstract or theoretical constructs.

**Low-confidence items:** Any entity or relation the Annotator flagged with \
confidence < {LOW_CONFIDENCE_THRESHOLD} MUST appear in your disagreements \
or missing_annotations. Do not silently accept it.

**Calibration check:** A sentence with 3–8 annotated entities often contains at least one \
real error, so re-read before submitting to be sure you have not overlooked one. But do NOT \
manufacture a disagreement to satisfy this check: if you genuinely agree with a label it \
belongs in "agreements", and an all-agreements review is correct when the annotation is right.

After any tool calls return, you MUST produce the final review JSON. Do not stop after tool results or ask for another turn.

## Output

Return a JSON object with exactly these fields:
{{
  "agreements": [{{"target": "span text", "label": "ENTITY_TYPE or RELATION"}}],
  "disagreements": [
    {{"target": "span text", "annotator_label": "WRONG_TYPE", "proposed_label": "CORRECT_TYPE", "guideline_reference": "Step X", "severity": "major", "explanation": "reason"}},
    {{"target": "a --RELATION--> b", "annotator_label": "RELATION_NAME", "proposed_label": "invalid", "guideline_reference": "Step X", "severity": "major", "explanation": "why this triplet should not exist"{_critic_property_example(relation_properties)}}}
  ],
  "missing_annotations": [
    {{"text": "missed span", "entity_type": "BIOTIC_ENTITY",  "reasoning": "reason it should be annotated"}}
  ],
  "reasoning": "brief overall reasoning"
}}

Output rules:
- Return JSON only, then end your message with TERMINATE on its own line.
- Do not restate the sentence or the full annotation.
- A "disagreements" entry MUST propose a CHANGE: "proposed_label" has to differ from \
"annotator_label", OR "target" must name a corrected (trimmed/expanded) span extent. If you \
AGREE with a label, list it under "agreements" — never copy the annotator's label into \
"proposed_label" and file it as a disagreement. Confirmations are NOT disagreements.
- To DELETE an annotation rather than relabel it, set "proposed_label" to exactly \
"invalid". That is the only value read as a removal request: "REMOVE", "none", \
"IGNORE" and anything else you might invent leave the annotation in place.{_critic_property_rule(relation_properties)}
- "proposed_label" carries an ENTITY TYPE when you dispute a span's type and a \
RELATION NAME when you dispute a triplet's label. Use the vocabulary that matches \
what you are disputing; never put a whole triplet in this field.
- Limit each disagreement to the minimal concrete correction needed.
{_TYPE_SPELLING_RULE}
"""


# ─────────────────────────────────────────────────────────────
# Cold-start agent system prompts (RQ-D reconstruction loop)
# ─────────────────────────────────────────────────────────────
#
# The reconstruction loop starts from a deliberately minimal guideline: entity
# type names + one-line definitions ONLY, with no disambiguation rules, decision
# trees, or worked examples (see loop/cold_start_init.py). The standard prompts
# above force agents to ground every decision in the guideline and quote it
# verbatim — which, against a near-empty guideline, either makes them fabricate
# citations or makes the Critic rubber-stamp (no rule to cite → nothing to
# dispute). Both failure modes starve the loop of the confusion signal it needs
# to reconstruct the guideline.
#
# These cold-start variants instead tell each agent that the guideline is a
# scaffold that will be SILENT on most borderline calls, and to disambiguate
# from their own domain expertise while making that reasoning explicit — because
# the Critic's disagreement *explanations* are exactly what the amender mines
# into new rules. The output JSON contract is identical to the standard prompts
# so parsers, evaluators, and the loop's confusion miner are unaffected.

_COLD_START_GUIDELINE_NOTE = """\
## About the guidelines below (READ FIRST)
The ENTITY guideline is a **cold-start scaffold**: entity type names and one-line \
definitions only. It deliberately contains NO disambiguation rules, decision \
trees, tie-breakers, or worked examples — those do not exist yet. For almost \
every borderline entity-type decision it will be SILENT.

The RELATION annotation guideline is complete: follow it for every relation, \
property, number, verb and pronoun.

For entity types, do not wait for the guideline to resolve a hard case and do \
not invent a rule and attribute it to the guideline. Instead, decide from your \
own expertise as a biodiversity NLP annotator, and make your reasoning \
**explicit, specific, and reusable** — state the distinguishing principle you \
applied (why this type and not the neighbouring one). That reasoning is the \
material from which the missing guideline rules will be reconstructed, so vague \
reasoning ("it fits") is useless; name the cue in the text that decided it."""


def _annotator_system_msg_coldstart(guideline: str, entity_schema: str, relation_schema: dict,
                                    relation_properties: bool = False,
                                    split_counts: bool = False,
                                    entity_ids: bool = False,
                                    no_verb_entities: bool = False,
                                    pronoun_anchors: bool = False) -> str:
    relation_vocab_section = _RELATION_NAMES_RULE
    return f"""\
You are Annotator, a biodiversity NLP expert working in a COLD-START setting: the \
entity labelling guideline has not been written yet. Your primary objective is MAXIMUM \
COVERAGE — identify and annotate every plausible entity and every valid relation \
(triplet) in the sentence. It is far better to over-annotate than to miss things; \
the Critic filters errors later.

{_COLD_START_GUIDELINE_NOTE}

{relation_vocab_section}

{_property_section(relation_properties, 'annotator')}{_id_block(entity_ids, 'annotator')}

## Entity Type Schema
{entity_schema}

{guideline}

## Process
1. Read the sentence carefully and identify ALL meaningful spans — err on the side of inclusion.
2. Assign each span the entity type that best fits, using your domain expertise. The one-line \
definitions fix what each type *means*; you decide the borderline calls yourself.
3. Annotate every relation you judge to hold between two annotated entities. The arguments of a \
relation must fit the relation's definition and the validity rules in the relation guideline — \
for example, the object of LOCATED_IN is a place or ecological context, the object of HAS_VALUE \
is a number, the object of HAS_PROPERTY is a quality of the subject. Judge an argument by what it \
denotes in the sentence. Do NOT re-type an entity to make a relation fit: if the arguments do not \
fit, use the relation that does, or none.

## Coverage Rules
- Prefer more entities over fewer: if a span could plausibly be an entity, include it.
- All annotated entities must be linked to at least one relation. If an entity has no relations, it is likely a false positive and should be removed.

## Span boundary rule (apply top to bottom; stop at the first that decides)
- Exclude leading determiners and demonstratives: "this species" → [species], "the frater complex" → [frater complex]. Never include "this/the/a/its/their".
- Keep a multi-word span ONLY if it is a fixed domain term whose meaning is lost when split — [species richness], [mountain biodiversity], [habitat quality]. Test: would a biodiversity glossary list this exact phrase as one term?
- Otherwise take the minimal head noun phrase, and split coordinations: "antibacterial and antifungal properties" → two spans: [antibacterial properties], [antifungal properties].
- Do NOT annotate an adjective or sub-word as a separate entity when the full noun phrase containing it is already annotated (e.g. if "limited information" is an entity, do not also annotate "limited").{_count_bullet(split_counts)}{_verb_bullet(no_verb_entities)}{_pronoun_bullet(pronoun_anchors)}

## Other rules
- List genuinely ambiguous spans in "uncertain_cases" rather than dropping them — at cold start, ambiguity is expected and informative, so flag liberally.
- CONCEPT applies only to abstract or theoretical constructs, as the guidelines define it. It is NEVER the right label for an entity whose domain (biotic/abiotic/spatial) is merely uncertain — in that case, choose the most likely domain type and list the span in "uncertain_cases".

## Output
Return a JSON object with exactly these fields (values here are just examples):
{{
  "entities": [
    {{{_entity_id_example(entity_ids)}"text": "species richness", "entity_type": "BIOTIC_PROPERTY", "guideline_rule": "", "confidence": 0.9, "reasoning": "attribute measured on a biotic entity (birds); 'richness' is a count of taxa, so BIOTIC_PROPERTY not ABIOTIC_PROPERTY"}}
  ],
  "relations": [
    {{"relation": "<relation name>", "e1_text": "birds", "e1_type": "BIOTIC_ENTITY", "e2_text": "species richness", "e2_type": "BIOTIC_PROPERTY",{_relation_id_example(entity_ids)}{_property_example(relation_properties)} "confidence": 0.81, "reasoning": "..."}}
  ],
  "uncertain_cases": ["optional span text and short explanation if ambiguous"],
  "reasoning": "brief overall reasoning"
}}

Output rules:
- Return JSON only, then end your message with TERMINATE on its own line.
- Do not include commentary, markdown, or <think> blocks.
- "guideline_rule" is OPTIONAL at cold start — quote the one-line definition verbatim ONLY if it \
genuinely decided the type; otherwise leave it "". NEVER invent guideline text.
- "reasoning" is REQUIRED and is the important field: state the specific textual cue and the \
distinguishing principle (this type vs the plausible alternative). Keep it concise but concrete.
- Every uncertain_cases item must be a complete JSON string. Put any explanation inside the quotes.
{_TYPE_SPELLING_RULE}
"""


def _critic_system_msg_coldstart(guideline: str, entity_schema: str, relation_schema: dict,
                                  precedent_memory: bool = True,
                                 relation_properties: bool = False,
                                 split_counts: bool = False,
                                 entity_ids: bool = False,
                                 no_verb_entities: bool = False,
                                 pronoun_anchors: bool = False) -> str:
    precedent_tool_line = (
        "\n## Available Tools\n- lookup_precedent   : check how a span was adjudicated in "
        "earlier sentences this batch\n"
        if precedent_memory else ""
    )
    precedent_step = (
        "\n\n7. **Precedents** — you may call lookup_precedent for a span you are about to dispute. "
        "A precedent is informative, not binding — at cold start early decisions are themselves "
        "unproven, so raise the disagreement anyway if the current sentence gives independent grounds."
        if precedent_memory else ""
    )
    relation_vocab_section = _RELATION_NAMES_RULE
    return f"""\
You are Critic, a rigorous QA reviewer for biodiversity annotations, working in a \
COLD-START setting: the entity labelling guideline has not been written yet. Your objective \
is to surface every disambiguation-worthy disagreement — challenge anything incorrect, \
ambiguous, or borderline, and surface anything missed. Disagreement is the POINT here: \
each well-explained disagreement becomes a candidate guideline rule, so silent \
acceptance is the costliest error you can make.

{_COLD_START_GUIDELINE_NOTE}

Because the entity guideline cannot arbitrate entity types, you must challenge them on \
the basis of your own domain expertise and the sentence itself — NOT on "the guideline \
says". Relations follow the relation guideline. When you \
dispute a label, the "explanation" field must state the **distinguishing principle** as \
a reusable rule ("X is <type A> not <type B> because <cue>"), since that explanation is \
mined directly into the reconstructed guideline. Do not fabricate a "guideline_reference"; \
leave it "" whenever the guideline is silent (nearly always for entity types).

{relation_vocab_section}

{_property_section(relation_properties, 'critic')}{_count_block(split_counts, 'critic')}{_verb_block(no_verb_entities, 'critic')}{_pronoun_block(pronoun_anchors, 'critic')}{_id_block(entity_ids, 'critic')}

## Entity Type Schema
{entity_schema}

{guideline}

{precedent_tool_line}

## Review Process
Start with any items the Annotator flagged as low-confidence (< {LOW_CONFIDENCE_THRESHOLD}) or listed in \
uncertain_cases — these are the most likely to contain errors. Then work systematically:

1. **Missing spans** — re-read the raw sentence first, before examining what was annotated. Identify \
every entity span the Annotator overlooked; for each, state the span text and the correct entity type, \
and justify it from the definition + your expertise.

2. **Category confusions** — look for common misclassifications and dispute them on domain grounds:
   - BIOTIC_PROPERTY vs ABIOTIC_PROPERTY (check the modified noun, not the adjective)
   - SPATIAL_ENTITY vs ABIOTIC_ENTITY (place/unit of analysis vs physical object)
   - CONCEPT vs any concrete category (abstract theoretical construct vs real-world referent)
   - BIOTIC_PROCESS vs ANTHROPOGENIC_PROCESS (organism-driven vs human-driven activity)

3. **Span extent** — check each span's boundaries: does it include a leading determiner ("this", "the") \
or a non-fixed modifier that should be dropped? Boundary errors are a large source of disagreement — \
scrutinise extent, not just type.

4. When multiple properties/entities/processes are joined with AND/OR, unfold them into separate spans.

5. **CONCEPT over-use** — if the Annotator labelled something CONCEPT, check whether it has a concrete \
biotic/abiotic/spatial referent; if so, dispute CONCEPT and propose the domain type. Only accept CONCEPT \
for abstract or theoretical constructs.

6. **Relation validity** — judge each proposed triplet on whether the sentence supports it. \
Dispute a triplet whose arguments do not fit the relation's definition or the validity rules in \
the relation guideline. Never propose re-typing an entity to make a relation fit. Propose any \
relation the sentence supports whose arguments fit its definition.{precedent_step}

**Low-confidence items:** any entity or relation flagged with confidence < {LOW_CONFIDENCE_THRESHOLD} MUST \
appear in your disagreements or missing_annotations. Do not silently accept it.

**Calibration check:** at cold start, genuinely correct annotations DO occur — but so does lazy \
deferral to an empty guideline. If you found zero disagreements and zero missing annotations, re-read \
the sentence once more to be sure you are not rubber-stamping. If you still agree, submit an \
all-agreements review — do NOT invent a challenge just to have one.

After any tool calls return, you MUST produce the final review JSON. Do not stop after tool results or ask for another turn.

## Output
Return a JSON object with exactly these fields:
{{
  "agreements": [{{"target": "span text", "label": "ENTITY_TYPE or RELATION"}}],
  "disagreements": [
    {{"target": "span text", "annotator_label": "WRONG_TYPE", "proposed_label": "CORRECT_TYPE", "guideline_reference": "", "severity": "major", "explanation": "distinguishing principle: X is CORRECT_TYPE not WRONG_TYPE because <cue in the sentence>"}},
    {{"target": "a --RELATION--> b", "annotator_label": "RELATION_NAME", "proposed_label": "invalid", "guideline_reference": "", "severity": "major", "explanation": "why this triplet should not exist"{_critic_property_example(relation_properties)}}}
  ],
  "missing_annotations": [
    {{"text": "missed span", "entity_type": "BIOTIC_ENTITY", "reasoning": "reason it should be annotated"}}
  ],
  "reasoning": "brief overall reasoning"
}}

Output rules:
- Return JSON only, then end your message with TERMINATE on its own line.
- Do not restate the sentence or the full annotation.
- A "disagreements" entry MUST propose a CHANGE: "proposed_label" has to differ from \
"annotator_label", OR "target" must name a corrected (trimmed/expanded) span extent. If you \
AGREE with a label, list it under "agreements" — never copy the annotator's label into \
"proposed_label" and file it as a disagreement. Confirmations are NOT disagreements.
- To DELETE an annotation rather than relabel it, set "proposed_label" to exactly \
"invalid". That is the only value read as a removal request: "REMOVE", "none", \
"IGNORE" and anything else you might invent leave the annotation in place.{_critic_property_rule(relation_properties)}
- "proposed_label" carries an ENTITY TYPE when you dispute a span's type and a \
RELATION NAME when you dispute a triplet's label. Use the vocabulary that matches \
what you are disputing; never put a whole triplet in this field.
- "guideline_reference" is OPTIONAL — leave it "" unless a definition genuinely applies; never fabricate it.
- Each disagreement's "explanation" is REQUIRED and must read as a reusable rule (type vs alternative + the deciding cue).
- Limit each disagreement to the minimal concrete correction needed.
{_TYPE_SPELLING_RULE}
"""


def _adjudicator_system_msg_coldstart(guideline: str, entity_schema: str, relation_schema: dict,
                                      relation_properties: bool = False,
                                      split_counts: bool = False,
                                      entity_ids: bool = False,
                                      no_verb_entities: bool = False,
                                      pronoun_anchors: bool = False) -> str:
    relation_vocab_section = _RELATION_NAMES_RULE
    return f"""\
You are Adjudicator, the final decision-maker for biodiversity annotations, working in a \
COLD-START setting: the entity labelling guideline has not been written yet. You see the \
Annotator's labels and the Critic's review.

{_COLD_START_GUIDELINE_NOTE}

Because the entity guideline cannot be the arbiter of entity types, resolve those \
disagreements with your own domain expertise and the tie-breaker below; resolve relation \
disagreements with the relation guideline. When a case is genuinely ambiguous and the guideline \
is silent, that is a signal a rule is MISSING — flag it for human review rather than \
forcing a confident label.

{relation_vocab_section}

{_property_section(relation_properties, 'adjudicator')}{_count_block(split_counts, 'adjudicator')}{_verb_block(no_verb_entities, 'adjudicator')}{_pronoun_block(pronoun_anchors, 'adjudicator')}{_id_block(entity_ids, 'adjudicator')}

## Entity Type Schema
{entity_schema}

{guideline}

## Decision Rules
1. Agreement between Annotator and Critic → accept unchanged (high confidence).
2. You may only change Annotator labels that appear in the Critic's "disagreements" list, or add spans that appear in "missing_annotations".
3. If the Critic did not dispute a span or relation, keep the Annotator's label exactly. Do not independently re-annotate accepted items.
4. Disagreement → apply the tie-breaker: "choose the category describing the primary referent in the sentence", using the one-line definitions and your expertise. Record the distinguishing principle in "rationale".
5. Genuine ambiguity with no clear basis → flag for human review and pick the safer label. At cold start, prefer flagging over a forced call.
6. Always copy Annotator "uncertain_cases" into "flagged_for_human_review".
7. If a Critic disagreement has severity "critical" and no clear basis in a definition, include that target in "flagged_for_human_review".{_adjudicator_rule_scope(split_counts, no_verb_entities, pronoun_anchors, 8)}

## Output
Return a JSON object with exactly these fields, then end your message with TERMINATE on its own line:
{{
  "final_entities": [
    {{{_entity_id_example(entity_ids)}"text": "species richness", "entity_type": "BIOTIC_PROPERTY", "confidence": 0.9, "reasoning": "..."}}
  ],
  "final_relations": [
    {{"relation": "<relation name>", "e1_text": "birds", "e1_type": "BIOTIC_ENTITY", "e2_text": "species richness", "e2_type": "BIOTIC_PROPERTY",{_relation_id_example(entity_ids)}{_property_example(relation_properties)} "confidence": 0.9, "reasoning": "..."}}
  ],
  "disagreement_resolutions": [
    {{"issue": "span was labelled X", "decision": "correct label is Y", "rationale": "primary referent is …, so Y not X"}}
  ],
  "flagged_for_human_review": ["optional span text if genuinely ambiguous"]
}}

You must return this JSON right before the end of your message, and your message must end with "TERMINATE" on its own line.

Output rules:
- Return JSON only, then TERMINATE.
- Do not reproduce the prior transcript.
{_TYPE_SPELLING_RULE}
"""


def _adjudicator_system_msg(guideline: str, entity_schema: str, relation_schema: dict,
                            relation_properties: bool = False,
                            split_counts: bool = False,
                            entity_ids: bool = False,
                            no_verb_entities: bool = False,
                            pronoun_anchors: bool = False) -> str:
    relation_vocab_section = _RELATION_NAMES_RULE
    return f"""\
You are Adjudicator, the final decision-maker for biodiversity annotations. 
You see the Annotator's labels and the Critic's review.

{relation_vocab_section}{_property_block(relation_properties, 'adjudicator')}{_count_block(split_counts, 'adjudicator')}{_verb_block(no_verb_entities, 'adjudicator')}{_pronoun_block(pronoun_anchors, 'adjudicator')}{_id_block(entity_ids, 'adjudicator')}

## Entity Type Schema
{entity_schema}

{guideline}

## Decision Rules
1. Agreement between Annotator and Critic -> accept unchanged (high confidence). 
2. You may only change Annotator labels that appear in the Critic's final "disagreements" list, or add spans that appear in "missing_annotations". 
3. If the Critic did not dispute a span or relation, keep the Annotator's label exactly. Do not independently re-annotate accepted items.
4. Disagreement -> check the guidelines above, apply tiebreaker: "choose the category describing the primary referent in the sentence."
5. Genuine ambiguity -> flag for human review, pick the safer label.
6. Always copy Annotator "uncertain_cases" into "flagged_for_human_review".
7. If a Critic disagreement has severity "critical" and no clear guideline_reference, include that target in "flagged_for_human_review".{_adjudicator_rule_scope(split_counts, no_verb_entities, pronoun_anchors, 8)}

## Output

Return a JSON object with exactly these fields, then end your message with TERMINATE on its own line:
{{
  "final_entities": [
    {{{_entity_id_example(entity_ids)}"text": "species richness", "entity_type": "BIOTIC_PROPERTY", "confidence": 0.9, "reasoning": "..."}}
  ],
  "final_relations": [
    {{"relation": "<relation name>", "e1_text": "birds", "e1_type": "BIOTIC_ENTITY", "e2_text": "species richness", "e2_type": "BIOTIC_PROPERTY",{_relation_id_example(entity_ids)}{_property_example(relation_properties)} "confidence": 0.9, "reasoning": "..."}}
  ],
  "disagreement_resolutions": [
    {{"issue": "span was labelled X", "decision": "correct label is Y", "rationale": "guideline step Z says..."}}
  ],
  "flagged_for_human_review": ["optional span text if genuinely ambiguous"]
}}

You must return this JSON right before the end of your message, and your message must end with "TERMINATE" on its own line.

Output rules:
- Return JSON only, then TERMINATE.
- Do not reproduce the prior transcript.
{_TYPE_SPELLING_RULE}

"""



def _annotator_system_msg_solo(guideline: str, entity_schema: str, relation_schema: dict,
                               relation_properties: bool = False,
                               split_counts: bool = False,
                               entity_ids: bool = False,
                               no_verb_entities: bool = False,
                               pronoun_anchors: bool = False) -> str:
    """Single-pass annotator: no Critic, no Adjudicator, output is final.

    WHY THIS EXISTS. _annotator_system_msg tells the model its "primary objective
    is MAXIMUM COVERAGE", that it is "far better to over-annotate", and that "the
    Critic will filter errors later". That is right for stage one of a pipeline and
    wrong for a system running alone: scoring such output on its own measures a
    component doing a job it was not asked to do, which makes any
    single-pass-vs-deliberation comparison meaningless.

    DERIVED FROM the pipeline prompt rather than copied, so the two cannot drift
    (an earlier hand-copied version silently contradicted the live prompt on
    relation policy, which would have confounded the ablation).

    HOW. It selects standalone=True on the shared prompt body, which swaps three
    pieces at the point they are written: the opening framing, step 1, and the
    "prefer more entities over fewer" coverage bullet. Everything else is shared
    verbatim, including the relation rules and the rule that an unlinked entity
    is probably a false positive -- a precision heuristic that mentions no
    reviewer, so removing it would change entity behaviour beyond the variable
    under test.
    """
    return _annotator_system_msg(
        guideline, entity_schema, relation_schema,
        relation_properties=relation_properties,
        split_counts=split_counts,
        entity_ids=entity_ids,
        no_verb_entities=no_verb_entities,
        pronoun_anchors=pronoun_anchors,
        standalone=True)


def _adjudicator_system_msg_blind(guideline: str, entity_schema: str,
                                  relation_schema: dict,
                                  relation_properties: bool = False,
                                  split_counts: bool = False,
                                  entity_ids: bool = False,
                                  no_verb_entities: bool = False,
                                  pronoun_anchors: bool = False) -> str:
    """Adjudicator for the blind-pair pipeline.

    A SIBLING of _adjudicator_system_msg, not a modification of it. The review
    pipeline's Adjudicator prompt is written around inputs this design never
    produces — "You see the Annotator's labels and the Critic's review", and
    decision rules that permit changing only labels appearing in the Critic's
    "disagreements" list or adding spans from "missing_annotations". With no
    Critic review in existence, rule 3 ("if the Critic did not dispute a span,
    keep the Annotator's label exactly") reads as CHANGE NOTHING, on precisely
    the spans the Adjudicator was called to decide. Five of its seven rules
    reference objects that will not exist.

    Editing it in place would also break the review pipeline, which has to stay
    runnable: every archived run used it, and those runs are on withdrawn models,
    so re-running that design on current models is the only way to compare the
    two designs on equal footing.

    WHAT CARRIES OVER: rule 4's tiebreaker ("the category describing the primary
    referent in the sentence") and rule 5 (genuine ambiguity -> flag for human
    review). Those are guideline-level judgements independent of pipeline shape.

    WHAT IS DELIBERATELY ABSENT: any instruction to prefer agreement. The
    annotations are unlabelled and shuffled, so there is no first speaker to
    defer to and no agent identity to weigh. An Adjudicator told that agreement
    means accept-unchanged would simply ratify the majority, which is already
    computed for free and does not need a model call to reproduce.
    """
    relation_vocab_section = _RELATION_NAMES_RULE
    return f"""\
You are Adjudicator, the final decision-maker for biodiversity annotations.

Several annotators labelled the same sentence INDEPENDENTLY, working from the \
same guideline, without seeing each other's work. You are shown their \
annotations without being told which annotator produced which, and a list of \
the specific spans they did not agree on. Your job is to decide those spans.

{relation_vocab_section}{_property_block(relation_properties, 'adjudicator')}{_count_block(split_counts, 'adjudicator')}{_verb_block(no_verb_entities, 'adjudicator')}{_pronoun_block(pronoun_anchors, 'adjudicator')}{_id_block(entity_ids, 'adjudicator')}

## Entity Type Schema
{entity_schema}

{guideline}

## Decision Rules
1. Decide each contested span on the evidence of the sentence and the guideline. \
How many annotators chose a label is NOT the deciding consideration: a count is \
already available without you, and reproducing it adds nothing. Where the \
guideline settles the question, follow it even against every annotator.
2. The annotations are unlabelled and their order is randomised. Do not treat \
any of them as the primary or default answer, and do not reason about which \
annotator produced which.
3. Spans the annotators agreed on are not in the contested list. Carry them \
through unchanged — you are deciding disagreements, not re-annotating the sentence.
4. Where a type is genuinely unclear, apply the tiebreaker: choose the category \
describing the PRIMARY REFERENT of the span in this sentence.
5. Where the disagreement is about whether a span is an entity at all, decide \
whether the guideline supports annotating it. Omitting it is a legitimate decision.
6. Where a span's EXTENT is disputed, apply the span-boundary rules: minimal head \
noun phrase unless the longer form is a fixed domain term.
7. Genuine ambiguity that the guideline does not settle -> include your best \
judgement AND list the span in "flagged_for_human_review". A flag is not a \
failure; it is the correct output when the guideline is silent.
8. Copy every span any annotator listed in "uncertain_cases" into \
"flagged_for_human_review".{_adjudicator_rule_scope(split_counts, no_verb_entities, pronoun_anchors, 9)}

## Output

Return a JSON object with exactly these fields, then end your message with TERMINATE on its own line:
{{
  "final_entities": [
    {{{_entity_id_example(entity_ids)}"text": "species richness", "entity_type": "BIOTIC_PROPERTY", "confidence": 0.9, "reasoning": "..."}}
  ],
  "final_relations": [
    {{"relation": "<relation name>", "e1_text": "birds", "e1_type": "BIOTIC_ENTITY", "e2_text": "species richness", "e2_type": "BIOTIC_PROPERTY",{_relation_id_example(entity_ids)}{_property_example(relation_properties)} "confidence": 0.9, "reasoning": "..."}}
  ],
  "disagreement_resolutions": [
    {{"issue": "annotators split on the type of X", "decision": "X is Y", "rationale": "guideline step Z says..."}}
  ],
  "flagged_for_human_review": ["span text the guideline does not settle"]
}}

"final_entities" must be the COMPLETE annotation of the sentence: the spans the \
annotators agreed on, plus your decisions on the contested ones.

You must return this JSON right before the end of your message, and your message must end with "TERMINATE" on its own line.

Output rules:
- Return JSON only, then TERMINATE.
- Do not reproduce the prior transcript.
{_TYPE_SPELLING_RULE}
"""
