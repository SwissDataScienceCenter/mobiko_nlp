"""
Single source of truth for text and entity-label normalisation.

Both halves of the paper are scored from the same run files through two
different stacks — RQ1 via ``evaluation/eval_layer1_output``, RQ2 via
``evaluation/eval_layer2_correlation`` — and until this module existed each one
carried its own copy of the sentence normaliser and its own alias table, while
the real formatting canonicaliser lived a third place again, in
``multi_agent_annotation_ag2``. Three copies agreed by luck rather than by
construction; an audit found the label paths had already diverged, with RQ1
scoring canonicalised labels and RQ2 scoring them as shipped.

Everything now imports from here. Stdlib only, no package imports, so the
pipeline, the loop modules and the eval scripts can all take it without
dragging anything heavy behind it.
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


# ───────────────────────────── text ─────────────────────────────

def normalize_text(text: Optional[str]) -> str:
    """Lowercase, collapse whitespace. The key for sentences and span text.

    Previously defined three times over: eval_layer1_output._normalize,
    eval_layer2_correlation._normalize and deliberation_history.norm. They were
    byte-identical, which is exactly the state in which one of them gets
    "improved" alone.

    Non-string input becomes "". Callers feed this raw model-generated JSON: a
    Critic in one run emitted a relation OBJECT where a span string belongs
    (3 fields in 2 of 155 records), which raised AttributeError deep inside the
    analysis and took the whole run out of the comparison. One malformed field
    should cost that field, not the run — the span simply fails to match, which
    is the correct outcome for a target that names nothing.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        return ""
    return " ".join(text.lower().split())


# ──────────────────────────── labels ────────────────────────────

_ENTITY_TYPE_ALIASES: Dict[str, str] = {
    # v1 -> v2 schema renames.
    "BIOTIC_COLLECTIVE_ENTITY": "BIOTIC_ENTITY",
    "ABIOTIC_COLLECTIVE_ENTITY": "ABIOTIC_ENTITY",
    # Observed misspellings. Listed EXPLICITLY rather than fuzzy-matched: a
    # near-miss repair that guesses would risk assigning the wrong label, which
    # is worse than scoring 0 on a visibly broken one.
    "ANTHROGENIC_ENTITY": "ANTHROPOGENIC_ENTITY",
    "ANTHROGENIC_PROCESS": "ANTHROPOGENIC_PROCESS",
    "ANTHROGENIC_PROPERTY": "ANTHROPOGENIC_PROPERTY",
}

# The schema list canonicalize_entity_type validates against when the
# orchestrator has not populated _ALL_ENTITY_TYPES (i.e. in every eval script).
# QUALITATIVE/QUANTITATIVE are PROPERTY, not ENTITY: the human gold types 339
# spans that way, and an earlier typo here flagged every one as off-schema.
_FALLBACK_ENTITY_TYPES: List[str] = [
    "ABIOTIC_ENTITY", "ABIOTIC_PROCESS", "ABIOTIC_PROPERTY",
    "ANTHROPOGENIC_ENTITY", "ANTHROPOGENIC_PROCESS", "ANTHROPOGENIC_PROPERTY",
    "BIOTIC_ENTITY", "BIOTIC_PROCESS", "BIOTIC_PROPERTY",
    "CONCEPT", "SPATIAL_ENTITY", "SPATIAL_PROPERTY", "TEMPORAL_ENTITY", "TEMPORAL_PROPERTY",
    "QUALITATIVE_PROPERTY", "QUANTITATIVE_PROPERTY",
]

# Populated in place by the orchestrator at run time. Mutated with
# .clear()/.update(), never rebound, so importers share the one set.
_ALL_ENTITY_TYPES: set = set()

# Labels that survive canonicalisation but are still not in the schema, counted
# per process so a run can report them instead of hiding them.
_OFF_SCHEMA_LABELS: Dict[str, int] = {}

# The relation vocabulary, populated in place by the orchestrator from the
# relation guide (Relation schema.csv). Mutated with .clear()/.update(), never
# rebound, so importers share the one set. Empty until a run loads the guide,
# and canonicalize_relation_type then validates against nothing rather than
# against a stale hard-coded list.
_ALL_RELATION_TYPES: set = set()

# Same bookkeeping as _OFF_SCHEMA_LABELS, for relation labels.
_OFF_SCHEMA_RELATIONS: Dict[str, int] = {}

RELATION_PREFIX = "RELATION"


# Punctuation is anything that is neither a word character nor whitespace.
_SPAN_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def _singular(token: str) -> str:
    """Strip an English plural ending from one token.

    Deliberately crude: it only has to map the singular and plural of one word
    onto the SAME string, and it is applied identically to both annotators, so
    an odd stem ("species" -> "specy") is harmless — both sides get it. The
    guards keep short tokens ("m", "is") and -ss words ("biomass") intact.
    """
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"                      # studies -> study
    if token.endswith(("sses", "xes", "ches", "shes", "zes")):
        return token[:-2]                            # processes -> process
    if token.endswith("s") and not token.endswith("ss"):
        return token[:-1]                            # assemblages -> assemblage
    return token


def canonical_span_text(text: Optional[str]) -> str:
    """The surface form of a span with the differences annotators asked to
    ignore taken out (Mark and Davnah, 2026-10): punctuation dropped, so
    "well-being." equals "well-being", and every token reduced to its singular,
    so "assemblages" equals "assemblage". Punctuation becomes a space before
    whitespace is collapsed, so "well-being" and "well being" also agree.

    Used by the 'normalized' endpoint-matching mode, which additionally requires
    the two spans to overlap in the sentence — this is a test of "the same
    mention, trimmed or inflected differently", never of two mentions that
    merely share words.
    """
    if not isinstance(text, str):
        return ""
    words = _SPAN_PUNCT.sub(" ", text.lower()).split()
    return " ".join(_singular(w) for w in words)


def canonicalize_entity_type(raw: Optional[str], record_off_schema: bool = True) -> str:
    """Normalise a label's FORMATTING. Never changes which label was meant.

    "BIOTIC ENTITY", "biotic  entity", " Biotic-Entity " -> "BIOTIC_ENTITY"

    Entity types are underscore-joined, like relation names (decided
    2026-11-13). Data written before that uses spaces ("BIOTIC ENTITY"); it is
    not rewritten — every reader goes through this function, which maps both
    spellings to the same label.

    A label that is STILL not in the schema after canonicalisation is returned
    unchanged and counted in ``_OFF_SCHEMA_LABELS`` — deliberately not dropped.
    Dropping spans would silently move recall, could orphan relations that
    reference them, and the human gold itself carries a handful of off-schema
    labels, so "off-schema" does not imply "wrong". Surface it, don't delete it.
    """
    if not raw:
        return ""
    text = str(raw).replace("_", " ").replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip().upper()
    if not text:
        return ""
    # Relation pseudo-labels (e.g. "RELATION:CAUSAL") are a different vocabulary
    # and are not validated against the entity schema.
    if text.startswith(RELATION_PREFIX):
        return text
    text = text.replace(" ", "_")
    text = _ENTITY_TYPE_ALIASES.get(text, text)
    valid = _ALL_ENTITY_TYPES or set(_FALLBACK_ENTITY_TYPES)

    # Missing separator: "QUANTITATIVEPROPERTY" -> "QUANTITATIVE_PROPERTY". Only
    # applied when inserting one separator yields EXACTLY ONE schema label, so
    # it is a deterministic repair rather than a guess.
    if text not in valid and "_" not in text:
        split = [f"{text[:i]}_{text[i:]}" for i in range(1, len(text))
                 if f"{text[:i]}_{text[i:]}" in valid]
        if len(split) == 1:
            logger.info("Recovered missing separator: %r -> %r", text, split[0])
            text = split[0]

    if text not in valid:
        if not record_off_schema:
            # A probe, not an emitted label: callers that are only asking "is this
            # an entity type?" (the Critic's polymorphic disagreement fields) must
            # not inflate the run's off-schema report.
            return text
        _OFF_SCHEMA_LABELS[text] = _OFF_SCHEMA_LABELS.get(text, 0) + 1
        if _OFF_SCHEMA_LABELS[text] == 1:  # log each novel label once per process
            logger.warning(
                "Off-schema entity type %r (canonicalised from %r) — kept, not "
                "dropped. Check the prompt or add it to the schema.", text, raw
            )
    return text


def normalize_label(raw: Optional[str], canon: bool = True) -> str:
    """Label key for scoring.

    canon=True   full formatting canonicalisation (the paper's primary
                 convention, and what the pipeline applies at emit time).
    canon=False  case/whitespace and the alias table only — the labels as the
                 model shipped them, modulo the v1->v2 rename. This is what
                 ``--as-is`` reports, and it exists so the formatting repair is
                 visible rather than assumed.
    """
    if canon:
        return canonicalize_entity_type(raw)
    upper = (raw or "").strip().upper()
    return _ENTITY_TYPE_ALIASES.get(upper, upper)


def off_schema_label_report() -> Dict[str, int]:
    """Off-schema labels seen so far this process, most frequent first."""
    return dict(sorted(_OFF_SCHEMA_LABELS.items(), key=lambda kv: -kv[1]))


def reset_off_schema_labels() -> None:
    _OFF_SCHEMA_LABELS.clear()


def canonicalize_relation_type(raw: Optional[str], record_off_schema: bool = True) -> str:
    """Normalise a RELATION label's formatting. Never changes which one was meant.

    "has property", "Has-Property", "HAS  PROPERTY" -> "HAS_PROPERTY".

    Relation names are underscore-joined (HAS_PROPERTY, LOCATED_IN), like entity
    types. The reasoning is the same as in canonicalize_entity_type, and so
    is the refusal to drop: a relation whose label is still unknown after
    canonicalisation is returned unchanged and counted in _OFF_SCHEMA_RELATIONS.
    Dropping it would remove a triplet a human might have accepted, and the
    relation vocabulary is still being revised.
    """
    if not raw:
        return ""
    text = str(raw).replace("-", " ").replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip().upper()
    if not text:
        return ""
    text = text.replace(" ", "_")

    if not _ALL_RELATION_TYPES:
        # No vocabulary loaded (eval scripts, or a corpus with no relations):
        # normalise formatting and validate against nothing.
        return text

    if text not in _ALL_RELATION_TYPES:
        if not record_off_schema:
            # Not an emitted label (e.g. the guide loader normalising its own
            # rows). Counting it would fill the run's off-schema report with
            # things no agent ever annotated.
            return text
        _OFF_SCHEMA_RELATIONS[text] = _OFF_SCHEMA_RELATIONS.get(text, 0) + 1
        if _OFF_SCHEMA_RELATIONS[text] == 1:  # log each novel label once
            logger.warning(
                "Off-schema relation %r (canonicalised from %r) — kept, not "
                "dropped. It is not in the relation guideline's list.",
                text, raw
            )
    return text


def off_schema_relation_report() -> Dict[str, int]:
    """Off-schema relation labels seen so far this process, most frequent first."""
    return dict(sorted(_OFF_SCHEMA_RELATIONS.items(), key=lambda kv: -kv[1]))


def reset_off_schema_relations() -> None:
    _OFF_SCHEMA_RELATIONS.clear()


# ─────────────────────── relation properties ───────────────────────

# An optional qualifier on a relation itself, not on its arguments: that the
# relation does NOT hold, that it holds in the negative direction, and so on.
# The same list, spelling and casing as RELATION_PROPERTIES in
# deploy_annotate/relation_annotation_page.py, so agent output and Mark's and
# Davnah's annotations share one convention and compare directly. That page
# ships in its own image and cannot import this module;
# tests/test_relation_properties.py fails if the two lists drift apart.
RELATION_PROPERTIES = ["Negation", "Negative_polarity", "Exclusive", "Dominance"]

# How the Critic says "this relation should carry NO property". It cannot write
# "none": that is one of the removal verdicts, and would delete the relation.
NO_PROPERTY = "No_property"

_RELATION_PROPERTY_BY_KEY = {p.upper(): p for p in RELATION_PROPERTIES}
# Listed explicitly, like the entity aliases — never fuzzy-matched.
_RELATION_PROPERTY_ALIASES = {"NEGATED": "Negation"}
_NO_PROPERTY_KEYS = {"", "NONE", "NULL", "N_A", "NA", "NO_PROPERTY"}
_OFF_SCHEMA_PROPERTIES: Dict[str, int] = {}


def canonicalize_relation_property(raw: Optional[str], record_off_schema: bool = True) -> str:
    """Normalise a relation PROPERTY. "" means the relation has none.

    "negation", "NEGATION", "negative polarity", "Negative-Polarity" -> the
    spelling in RELATION_PROPERTIES. Anything else is a custom property, which
    the annotators also use ("certainty_medium", "strong", "only"): it is
    normalised the way the annotation page normalises a typed one — runs of
    non-alphanumerics become "_", the annotator's casing is kept — and counted,
    not dropped, exactly as an off-schema relation label is.
    """
    if raw is None or not isinstance(raw, str):
        return ""
    text = re.sub(r"[^A-Za-z0-9]+", "_", raw.strip()).strip("_")
    key = text.upper()
    if key in _NO_PROPERTY_KEYS:
        return ""
    if key in _RELATION_PROPERTY_BY_KEY:
        return _RELATION_PROPERTY_BY_KEY[key]
    if key in _RELATION_PROPERTY_ALIASES:
        return _RELATION_PROPERTY_ALIASES[key]
    if record_off_schema:
        _OFF_SCHEMA_PROPERTIES[text] = _OFF_SCHEMA_PROPERTIES.get(text, 0) + 1
        if _OFF_SCHEMA_PROPERTIES[text] == 1:
            logger.warning("Custom relation property %r (from %r) — kept. The fixed "
                           "set is %s.", text, raw, RELATION_PROPERTIES)
    return text


def off_schema_property_report() -> Dict[str, int]:
    """Custom relation properties seen so far this process, most frequent first."""
    return dict(sorted(_OFF_SCHEMA_PROPERTIES.items(), key=lambda kv: -kv[1]))


def reset_off_schema_properties() -> None:
    _OFF_SCHEMA_PROPERTIES.clear()
