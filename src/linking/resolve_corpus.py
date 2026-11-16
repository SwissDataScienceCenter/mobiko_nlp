"""
Produce the resolution table: one row per mention, saying which entity it is.

This is the deliverable. Everything else in `src/linking` either builds the
vocabulary it consults or measures how well it does; this is the file that other
work joins against.

The contract
------------
One JSONL row per mention. **Two mentions denote the same entity if and only if
they carry the same ``entity_id``.**

Rows are keyed by ``mention_id``, not by ``uid``. The annotation files carry a
``uid`` per span, but it is not unique — not across annotators, and not even
within one file. In Mark's file alone 15 uids are reused: mostly a span recorded
twice identically, and once (`359f7971e0`, "species" at sentence 159) the same
span annotated BIOTIC_ENTITY and TEMPORAL_PROPERTY, an unresolved type conflict.

Keying on uid would silently drop rows or merge two entities. So ``mention_id``
is ``<file>:<uid>#<occurrence>``, and ``uid`` is kept on every row because that
is what a relation file joins against inside its own annotator's data. The reuse
count is reported in the sidecar rather than repaired here: these are the
annotators' files, and quietly collapsing their duplicates would change span
counts that other analyses depend on. That is the whole de-duplication story, and it
is a plain equality test rather than a similarity score anyone has to threshold.

An ``entity_id`` is either

  * a type-scoped authority identity — ``SPATIAL_ENTITY@https://sws.geonames.org/1562822/``
    — when the mention grounded, or
  * a project-local id — ``mobiko:e<hash>`` — when nothing in any authority
    matched, or
  * ``null``, when the matcher found candidates and deliberately declined to
    choose between them.

Nothing is ever deleted or rewritten. Every mention keeps its own row with its
offsets and provenance, and a merge is expressed by two rows sharing an
``entity_id``. A bad merge is therefore reversible, which is the property that
made modifier-preserving granularity the safe default in the first place.

Why the entity id carries the full label
----------------------------------------
The label schema has two layers: an ontological **role** (entity, process,
property, concept) and a **domain** (abiotic, biotic, spatial, …). Identity is
the **pair**, so `habitat` typed ABIOTIC / BIOTIC / SPATIAL_ENTITY is three
nodes — and all three carry the same ``authority_uri``, ENVO:01000739. The
ontological entity they share is stated explicitly rather than by merging them.

    entity_id      ABIOTIC_ENTITY@…/ENVO_01000739
                   BIOTIC_ENTITY@…/ENVO_01000739
                   SPATIAL_ENTITY@…/ENVO_01000739
    authority_uri  http://purl.obolibrary.org/obo/ENVO_01000739   (all three)

In RDF that is three nodes with `skos:exactMatch` to one ENVO term. Both
directions stay recoverable: a consumer wanting the labels apart has them, and
one wanting them together groups on `authority_uri`.

``surface_key`` is the same handle for entities no authority covers — the words
with the label stripped — so `species` under three labels can still be gathered
without being merged.

Why relations are untouched
---------------------------
Relations stay exactly where they are, in the input files. When their mapping is
built later it is a join on ``uid`` against this table — no rework on either
side. That is the reason ``uid`` is the key and not, say, a normalised string.

Coordinated spans
-----------------
A span covering a coordination denotes more than one thing, so it is emitted as
a container row with no ``entity_id`` plus one row per part. "eastern and
western slopes" is not an entity; "eastern slopes" and "western slopes" are.
Parts carry ``split_from`` and a ``mention_id`` suffixed ``.1``, ``.2``, so the
original span is always recoverable and a run with splitting disabled produces a
strict subset of the rows rather than different ones.

Why ambiguous mentions get no id
--------------------------------
Because the matcher declined on purpose. Minting a project-local entity for the
eight uses of "the lake" would assert they are one lake — the exact guess that
was refused. They are carried in the table, with their candidates, awaiting a
tier that has sentence context or resolved coreference.

Usage
-----
    python -m src.linking.resolve_corpus --out output/resolution.jsonl
    python -m src.linking.resolve_corpus --input run.jsonl --out out.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
from functools import lru_cache
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from src.linking.authorities.registry import ARTIFACT_DIR
from src.linking.cluster import (build_clusters, content_key, entity_id,
                                 link_signatures, rank_by_document_frequency,
                                 singular_form, split_entity_type, surface_key)
from src.linking.dictionary import Dictionary
from src.linking.split_spans import SpanSplitter, may_split
from src.linking.match import TIER_ORDER, Outcome, tier_of
from src.linking.match import resolve as _resolve_uncached
from src.linking import wordnet_guard
from src.linking.mention_norm import NORMALIZER_VERSION, expand_abbreviations, normalize_key

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multi_agent_annotation"))
from label_norm import canonicalize_entity_type  # noqa: E402

logger = logging.getLogger(__name__)

# A new source abstract starts here. The annotation files concatenate 15
# abstracts into one pseudo-document with doc_id "abstracts", so taking that
# field at face value makes document frequency identically 1 and destroys the
# only signal that separates domain vocabulary from one author's habit. The
# same boundary, and the same regex, are used by
# scripts/add_coref_annotations.py, which notes that "[results]"/"[methods]"
# are sections WITHIN an abstract and must not split.
import re as _re
DOC_BOUNDARY_RE = _re.compile(r"^\s*\[abstract\]", _re.I)

DEFAULT_INPUTS = [
    Path("data/aug_runs/combined_M_D_Mark_postprocessed.jsonl"),
    Path("data/aug_runs/combined_M_D_Davnah_merged_postprocessed.jsonl"),
]

# Outcomes that get a project-local entity. AMBIGUOUS is excluded on purpose —
# see the module docstring.
CLUSTERED_OUTCOMES = (Outcome.NIL, Outcome.UNROUTED)


@lru_cache(maxsize=500_000)
def resolve(dictionary, text: str, entity_type: str, tier: str = "all"):
    """``match.resolve``, once per (text, type) in a run.

    The answer depends only on these and the dictionary, and most mentions
    repeat ("elevation", "species"): 2,251 distinct of 3,484 on
    second_iteration, fewer as the corpus grows. Results are never modified
    after they are returned, so rows can share one.
    """
    return _resolve_uncached(dictionary, text, entity_type, tier=tier)


def _synthetic_uid(doc_id: str, sent_i: int, start, end, text: str) -> str:
    """A stable uid for input that carries none.

    The human files stamp ``uid`` on every span, but agent output does not — its
    entities have only text, type, confidence and reasoning, with no offsets
    either. Deriving one from the position and the text keeps the table keyed
    uniformly, and keeps it reproducible: the same input yields the same uid.
    """
    payload = f"{doc_id}|{sent_i}|{start}|{end}|{text}".encode("utf-8")
    return "syn" + hashlib.sha256(payload).hexdigest()[:10]


def _iter_records(path: Path) -> Iterator[dict]:
    """Records from a file that is either JSONL or one whole JSON document.

    Both shapes are in use and they are not distinguishable by extension: the
    postprocessed gold is JSONL, while the relation-annotation inputs are a
    single pretty-printed object — and those are the only files that carry
    ``concept_text``, so a JSONL-only reader silently cannot see it.
    """
    text = path.read_text(encoding="utf-8")
    try:
        whole = json.loads(text)
    except json.JSONDecodeError:
        pass
    else:
        yield from (whole if isinstance(whole, list) else [whole])
        return
    for line_i, line in enumerate(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            logger.warning("%s: unparseable line %d, skipped", path, line_i)


_TOKEN_TRIM = " \t\n.,;:!?()[]{}\"'`"

# The annotation tool writes a bare "x " in front of the value, on 190 of the
# 281 concept_texts in the human files. It is the tool's artefact and not
# something an annotator typed, which is measurable: 183 of the 190 strip back
# to the span text exactly, and the other 7 strip back to a real correction —
# "x antibacterial properties" for the span `properties`, "x high altitudes" for
# `altitudes`. So the prefix is removed and the value used, rather than treated
# as grounds for throwing the value away (which is what happened until 11 Sep,
# and cost those 7 corrections).
_TOOL_PREFIX = _re.compile(r"^\s*x\s+", _re.IGNORECASE)


def _tokens(text: str) -> List[str]:
    """Words, with punctuation trimmed from each token's edges.

    Trimming per token matters: `normalize_key` only strips punctuation from the
    ends of the whole string, so a sentence ending "...topographic relief."
    yields the token `relief.`, and a naive containment test then reports
    `relief` as missing from a sentence that plainly contains it. That bug
    rejected most of the valid concept_texts on the first attempt.
    """
    return [t for t in (tok.strip(_TOKEN_TRIM)
                        for tok in normalize_key(text).replace("-", " ").split())
            if t]


def validate_concept_text(concept: str, sentence: str,
                          document: Optional[str] = None) -> Optional[str]:
    """Which scope supports this ``concept_text``: "sentence", "document", or None.

    **Provenance only. This decides nothing.** It once gated whether a
    ``concept_text`` was used at all; the value is now simply trusted (see
    `iter_spans`). What this still answers is worth recording on the row:
    whether the annotator restated the text or reached beyond it, which is the
    difference between a span repair and a piece of outside knowledge.

    Token containment, not substring. A substring test would reject the valid
    cases: "annual rainfall" carries concept_text "high annual rainfall" because
    `high` distributes across a conjunction, and that phrase is not contiguous
    in "areas of high temperatures, annual rainfall and topographic relief".
    Every token IS present, so containment accepts it.

    The document is checked when the sentence does not support the value,
    because the most valuable corrections are exactly the ones that reach beyond
    it: the annotators expand abbreviated binomials, turning the span `frater`
    into `Myotis frater` and `javanicus` into `Pipistrellus javanicus` using a
    genus named earlier in the abstract. Those are worth honouring — a full
    binomial is what GBIF can match, and a bare epithet is not.

    Both scopes still reject the corrupt values, and on this data almost every
    rejection is one artefact rather than a judgement call: 190 of the 195
    rejected values are the annotation tool's placeholder, the literal token
    "x" prefixed to the span text ("x three", "x phylogenetic", "x Bacillota").
    The remaining five are genuine corruptions — "Helarctos malayanus" recorded
    as "Helarctos Malayans", "predator presence" as "predator changed".
    """
    if not concept:
        return None
    want = _tokens(concept)
    if not want:
        return None
    if sentence and all(t in set(_tokens(sentence)) for t in want):
        return "sentence"
    if document and all(t in set(_tokens(document)) for t in want):
        return "document"
    return None


def iter_spans(path: Path) -> Iterator[dict]:
    """Yield one dict per span, from either file shape in use."""
    seen_uids: Counter = Counter()
    for obj in _iter_records(path):
        base_doc = obj.get("doc_id") or path.stem
        sentences = obj.get("sentences")
        blocks = sentences if isinstance(sentences, list) else [obj]
        document = " ".join((b.get("text") or b.get("sentence") or "")
                            for b in blocks if isinstance(b, dict))
        sub_doc = 0
        for sent_i, s in enumerate(blocks):
            if not isinstance(s, dict):
                continue
            sentence = s.get("text") or s.get("sentence") or ""
            if DOC_BOUNDARY_RE.match(sentence):
                sub_doc += 1
            doc_id = f"{base_doc}#{sub_doc:02d}"
            for sp in (s.get("spans") or s.get("entities") or []):
                if not isinstance(sp, dict):
                    continue
                text = (sp.get("text") or "").strip()
                if not text:
                    continue
                start, end = sp.get("start_char"), sp.get("end_char")
                uid = sp.get("uid") or _synthetic_uid(doc_id, sent_i, start, end, text)
                seen_uids[uid] += 1
                occurrence = seen_uids[uid]
                recorded = (sp.get("concept_text") or "").strip() or None
                concept = (_TOOL_PREFIX.sub("", recorded).strip() or None
                           if recorded else None)
                scope = validate_concept_text(concept, sentence, document) if concept else None
                yield {
                    "mention_id": f"{path.stem}:{uid}#{occurrence}",
                    "uid_occurrence": occurrence,
                    "source_file": path.name,
                    "uid": uid,
                    "doc_id": doc_id,
                    "sent_index": sent_i,
                    "sentence": sentence,
                    "start_char": start,
                    "end_char": end,
                    "text": text,
                    "entity_type": canonicalize_entity_type(
                        sp.get("type") or sp.get("entity_type") or ""),
                    # Optional, and a FALLBACK: the span as written is tried
                    # first, and the annotator's value is consulted only when
                    # nothing matched it (`_try_concept_text`). ``concept_text``
                    # keeps the value exactly as recorded, so the row stays a
                    # faithful record; ``_concept`` is the form actually tried,
                    # with the tool's prefix removed. ``concept_text_scope`` is
                    # provenance only — whether the text happens to contain the
                    # value — and decides nothing.
                    "concept_text": recorded,
                    "concept_text_scope": scope,
                    "concept_text_tool_prefix": bool(recorded and concept != recorded),
                    "_concept": concept,
                    "canonical_text": text,
                    "concept_source": "surface",
                }


def _try_abbreviation(dictionary, sp: dict, nil_result, tier: str = "all"):
    """The mention with place-name abbreviations written out, tried on NIL.

    "Mt. Kilimanjaro" matched nothing while "Mount Kilimanjaro" grounded to
    geonames:157452, so one mountain was two nodes. Second in the precedence,
    straight after the span itself: an expansion changes no word's meaning, so
    it is a closer reading of what the annotator marked than either the
    annotator's concept_text or a singularised form.

    **Only a LINK is accepted**, as in every fallback here.
    """
    alt = expand_abbreviations(sp["canonical_text"])
    if not alt:
        return nil_result, sp
    res = resolve(dictionary, alt, sp["entity_type"], tier)
    if res.outcome is not Outcome.LINKED:
        return nil_result, sp
    return res, {**sp, "canonical_text": alt, "concept_source": "abbreviation"}


def _try_concept_text(dictionary, sp: dict, nil_result, tier: str = "all"):
    """The annotator's value, tried when the span as written matched nothing.

    **This is not about distrusting the value.** `concept_text` is sound: of the
    281 values in the human files, 5 are corrupt — under 2% — and the 190 that
    look like junk are one tool artefact (a bare "x " prefix, stripped in
    `iter_spans`), not annotator error. Nothing here tests the value against the
    text, and nothing rejects it for being unsupported.

    **The span comes first because of what the values mostly are** (decision,
    11 Sep, reversing the original `concept_text` > surface precedence). Most of
    them extend the span rather than correct it, and an extension names a
    *different entity* under §6, where identity is modifier-preserving. Measured
    across both human files, preferring `concept_text` grounded 5 mentions and
    cost 7 — and four of the seven were extensions giving up a link that is
    correct for the span the annotator actually marked:

        biomass           -> trout biomass           gave up ENVO:01000155
        water temperature -> Peak water temperature  gave up ENVO:09200014
        grassland         -> grassland remnants      gave up ENVO:01001206
        insect            -> insect groups           gave up gbif:216

    `trout biomass` is not ENVO's `biomass` and should not be linked to it, so
    there is nothing to recover there — the span is simply the better thing to
    look up. Going span-first keeps all 5 gains (`insignis` ->
    *Tadarida insignis*, `frater` -> *Myotis frater*, `javanicus`, `huttonii`,
    and `introduced predator` -> `predator` in ECOCORE) and none of the losses.

    **Only a LINK is accepted**, the standard `_try_singular` already sets, so a
    fallback can add grounding and never take an answer away.

    Reached only on NIL. An AMBIGUOUS span is a deliberate refusal, not a
    failure to find anything, and is left alone.
    """
    alt = sp.get("_concept")
    if not alt or alt == sp["canonical_text"]:
        return nil_result, sp
    res = resolve(dictionary, alt, sp["entity_type"], tier)
    if res.outcome is not Outcome.LINKED:
        return nil_result, sp
    scope = sp.get("concept_text_scope") or "external"
    return res, {**sp, "canonical_text": alt,
                 "concept_source": f"concept_text:{scope}"}


def _try_singular(dictionary, sp: dict, nil_result, tier: str = "all"):
    """One more attempt at a mention nothing matched, using its singular.

    Third in the canonical-form precedence, after `concept_text` and the
    surface form, and reached only when the surface form matched nothing — so
    it can add grounding but never take an answer away.

    **Only a LINK is accepted.** The singular is a hypothesis about what the
    plural denotes; a hypothesis that grounds cleanly is evidence, while one
    that comes back ambiguous says only that the singular is ambiguous, which
    is a fact about a form the annotator did not write. Adopting that would
    strip 15 mentions of an entity_id they currently have — `landscapes` would
    inherit `landscape`'s refusal — and buy nothing. They stay NIL and keep
    their project-local identity.

    Identity does not move either way: `content_key` lemmatises every token, so
    the plural and the singular already share a key.
    """
    alt_text = singular_form(sp["canonical_text"])
    if not alt_text:
        return nil_result, sp
    alt = resolve(dictionary, alt_text, sp["entity_type"], tier)
    if alt.outcome is not Outcome.LINKED:
        return nil_result, sp
    return alt, {**sp, "canonical_text": alt_text, "concept_source": "singular"}


CANDIDATES_KEPT = 20

# GeoNames feature codes of mountains, which get their GMBA range as a crosswalk.
MOUNTAIN_CODES = frozenset({"T.MT", "T.MTS", "T.PK", "T.PKS", "T.RANGE", "T.HLLS",
                            "T.MASS", "T.UPLD", "T.PLAT", "T.PLATS", "T.RDGE"})


def gmba_link(dictionary, authority_uri: Optional[str], cache: dict) -> Optional[dict]:
    """The GMBA range of a linked place and its parents, or None.

    A mention linked to GMBA is its own range. A GeoNames mountain (Mount
    Kilimanjaro, Taita Hills) is crosswalked when its name finds exactly one
    linkable GMBA range; a name GMBA lists twice is left alone rather than
    guessed. ``path`` runs from the range's parent up to the continent level,
    so "everything in the Eastern Arc Mountains" is a graph walk.
    """
    if not authority_uri:
        return None
    if authority_uri in cache:
        return cache[authority_uri]
    out = None
    c = dictionary.concept(authority_uri)
    start = None
    if c and c["source"] == "gmba":
        start, crosswalk = c, False
    elif c and c["source"] == "geonames" and c["namespace"] in MOUNTAIN_CODES \
            and "gmba" in dictionary.sources_for("SPATIAL_ENTITY"):
        hits = {m.uri for m in dictionary.lookup(normalize_key(c["label"]), ["gmba"])}
        if len(hits) == 1:
            start, crosswalk = dictionary.concept(hits.pop()), True
    if start:
        path, seen = [], {start["uri"]}
        parent = start["namespace"].rsplit("|", 1)[-1]
        while parent:
            p = dictionary.concept(f"urn:gmba:v2:{parent}")
            if not p or p["uri"] in seen:
                break
            seen.add(p["uri"])
            path.append({"uri": p["uri"], "curie": p["curie"], "label": p["label"],
                         "feature": p["namespace"].rsplit("|", 1)[0]})
            parent = p["namespace"].rsplit("|", 1)[-1]
        out = {"uri": start["uri"], "curie": start["curie"], "label": start["label"],
               "wikidata": start["definition"], "crosswalk": crosswalk, "path": path}
    cache[authority_uri] = out
    return out


def _candidates(res) -> Optional[List[dict]]:
    """The ambiguous mention's candidates, at most CANDIDATES_KEPT of them."""
    if not res.candidates or len(res.candidates) > CANDIDATES_KEPT:
        return None
    return [{"uri": m.uri, "curie": m.curie, "label": m.label, "source": m.source,
             "scope": m.scope, "rank": m.rank}
            for m in sorted(res.candidates, key=lambda m: m.uri)]


def _code_version() -> Optional[str]:
    """Git sha of the tree that produced this table, or None, visibly."""
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           cwd=Path(__file__).resolve().parent,
                           capture_output=True, text=True, timeout=5)
        sha = r.stdout.strip()
        if not sha:
            return None
        st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                            cwd=Path(__file__).resolve().parent,
                            capture_output=True, text=True, timeout=10)
        return f"{sha}-dirty" if st.stdout.strip() else sha
    except Exception:
        return None


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ARTIFACT_DIR)
    ap.add_argument("--input", type=Path, action="append", dest="inputs")
    ap.add_argument("--out", type=Path, default=Path("output/resolution.jsonl"))
    ap.add_argument("--no-split", action="store_true",
                    help="skip coordination splitting even when the parser is present")
    ap.add_argument("--no-abbreviations", action="store_true",
                    help="do not retry an unmatched mention with place-name "
                         "abbreviations written out (`Mt. Kenya` -> `Mount Kenya`)")
    ap.add_argument("--no-singular", action="store_true",
                    help="do not retry an unmatched mention with its head noun "
                         "singularised (`glaciations` -> `glaciation`)")
    ap.add_argument("--gap-report", type=Path, default=None,
                    help="also write the unresolved clusters ranked by document "
                         "frequency: the measured ontology coverage gap")
    ap.add_argument("--linked-report", type=Path, default=None,
                    help="also write one row per GROUNDED entity — the mirror of "
                         "--gap-report, and what a precision check reads")
    ap.add_argument("--entity-report", type=Path, default=None,
                    help="also write one row per entity, grounded and project-local "
                         "together, with a status column")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        d = Dictionary.open(args.dir)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    inputs = args.inputs or DEFAULT_INPUTS
    for p in inputs:
        if not p.exists():
            print(f"missing input: {p}", file=sys.stderr)
            return 1

    splitter = None if args.no_split else SpanSplitter()
    if splitter and not splitter.available:
        print(f"  note: coordination splitting is OFF — {splitter.error}")

    # Pass 0 — collect, then split coordinated spans into their parts.
    raw: List[dict] = []
    for path in inputs:
        raw.extend(iter_spans(path))

    n_split = 0
    if splitter and splitter.available:
        # Only sentences with a span that could be split are parsed (see
        # may_split); the parser is otherwise nearly all of the running time.
        by_sentence: Dict[str, list] = {}
        for i, sp in enumerate(raw):
            if may_split(sp["text"]):
                by_sentence.setdefault(sp["sentence"], []).append(
                    (i, sp["start_char"], sp["end_char"]))
        expanded: List[dict] = []
        for sp in raw:
            sp["split_from"] = None
            sp["part_index"] = None
        for i, sres in splitter.split_many(list(by_sentence.items())).items():
            raw[i]["_split"] = sres
        for sp in raw:
            sres = sp.pop("_split", None)
            expanded.append(sp)
            if not sres:
                continue
            n_split += 1
            sp["split_into"] = len(sres.parts)
            for k, part in enumerate(sres.parts, 1):
                child = dict(sp)
                child.pop("split_into", None)
                child.update({
                    "mention_id": f"{sp['mention_id']}.{k}",
                    "text": part,
                    "canonical_text": part,
                    "concept_source": f"split:{sres.pattern}",
                    "split_from": sp["text"],
                    "part_index": k,
                })
                expanded.append(child)
        raw = expanded

    # Pass 1 — resolve every mention against the authorities.
    rows: List[dict] = []
    stats: Counter = Counter()
    reused_uids = 0
    n_singular = 0
    n_abbrev = 0
    n_concept = 0
    concept_stats: Counter = Counter()
    if True:
        for sp in raw:
            if sp.get("part_index") is None and sp["uid_occurrence"] > 1:
                reused_uids += 1
            # The span as written first; then with place-name abbreviations
            # written out; then the annotator's concept_text; then the singular. Each later step is reached only when the one
            # before it matched nothing, and each accepts only a LINK, so a
            # fallback can add grounding but never take an answer away.
            # The chain runs on the primary tier, then — for a mention still NIL
            # — once per later tier, in order, taking a later tier's answer only
            # when it is a LINK. See match.TIER_ORDER.
            first = sp
            for tier in TIER_ORDER:
                sp = first
                r = resolve(d, sp["canonical_text"], sp["entity_type"], tier)
                if r.outcome is Outcome.NIL and not args.no_abbreviations:
                    r, sp = _try_abbreviation(d, sp, r, tier)
                if r.outcome is Outcome.NIL:
                    r, sp = _try_concept_text(d, sp, r, tier)
                if r.outcome is Outcome.NIL and not args.no_singular:
                    r, sp = _try_singular(d, sp, r, tier)
                if tier == "primary":
                    primary = (r, sp)
                    if r.outcome is not Outcome.NIL:
                        break
                elif r.outcome is Outcome.LINKED:
                    break
                else:
                    r, sp = primary
            n_abbrev += int(sp["concept_source"] == "abbreviation")
            n_concept += int(sp["concept_source"].startswith("concept_text:"))
            n_singular += int(sp["concept_source"] == "singular")
            concept_stats[sp["concept_source"]] += 1
            stats[r.outcome.value] += 1
            rows.append({**sp, "_res": r})

    # Pass 2 — decide identity. A mention carries up to two signatures, its
    # content key and the concept it grounded to, and both are evidence of the
    # same identity; connected components over them use each where it is strong.
    sigs = []
    for r in rows:
        res = r["_res"]
        if res.outcome is Outcome.AMBIGUOUS or r.get("split_into"):
            # A container row for a coordination denotes no single entity; its
            # parts do.
            r["_sig"] = None
            continue
        # Both signatures carry the FULL label: joining on the role alone would
        # merge the three habitat nodes back together through their shared URI.
        key_sig = ("key", content_key(r["canonical_text"], r["entity_type"]))
        uri_sig = (("uri", r["entity_type"], res.match.uri)
                   if res.outcome is Outcome.LINKED else None)
        r["_sig"] = key_sig
        sigs.append((key_sig, uri_sig))
    comp = link_signatures(sigs)

    # Name each component: its authority URI where it has one, else its key.
    # Both are the smallest of the component's, never the first one seen, so
    # the name does not depend on the order of the input files or rows.
    comp_uri: Dict[object, str] = {}
    comp_key: Dict[object, tuple] = {}
    comp_uris: Dict[object, set] = defaultdict(set)
    comp_keys: Dict[object, set] = defaultdict(set)
    uri_tier: Dict[str, int] = {}
    for r in rows:
        if r["_sig"] is None:
            continue
        c = comp[r["_sig"]]
        comp_keys[c].add(r["_sig"][1])
        if r["_res"].outcome is Outcome.LINKED:
            comp_uris[c].add(r["_res"].match.uri)
            rank = TIER_ORDER.index(tier_of(r["_res"].match.group))
            uri_tier[r["_res"].match.uri] = min(rank, uri_tier.get(r["_res"].match.uri, rank))
    for c, keys in comp_keys.items():
        comp_key[c] = min(keys)
        if comp_uris.get(c):
            # Earliest tier first, then the smallest URI: `temperature` (PATO)
            # and `temperatures` (MeSH, a later tier) are one entity, and plain
            # min() named it after MeSH because "http://id.nlm..." sorts first.
            comp_uri[c] = min(comp_uris[c], key=lambda u: (uri_tier.get(u, 0), u))

    def _entity_of(row) -> Optional[str]:
        if row["_sig"] is None:
            return None
        c = comp[row["_sig"]]
        if c in comp_uri:
            return f"{row['entity_type']}@{comp_uri[c]}"
        return entity_id(comp_key[c])

    def _aliases_of(row) -> Optional[List[str]]:
        """Every other id this entity has, or would have in another corpus.

        A component is named by its smallest URI, else its smallest key. When
        new papers chain two components together, or a mention first links to
        an authority, the name changes. Each id the entity could carry on its
        own (one per content key, one per URI) is kept here, so an id stored
        anywhere earlier can still be found.
        """
        if row["_sig"] is None:
            return None
        c = comp[row["_sig"]]
        ids = {entity_id(k) for k in comp_keys[c]}
        ids |= {f"{row['entity_type']}@{u}" for u in comp_uris.get(c, ())}
        ids.discard(_entity_of(row))
        return sorted(ids) or None

    to_cluster = [(r["mention_id"], r["canonical_text"], r["entity_type"], r["doc_id"])
                  for r in rows if r["_res"].outcome in CLUSTERED_OUTCOMES]
    clusters = build_clusters(to_cluster)

    # Every label any annotator gave this entity, so the merge discards nothing.
    entity_labels: Dict[str, Counter] = {}
    for r in rows:
        eid = _entity_of(r)
        if eid:
            entity_labels.setdefault(eid, Counter())[r["entity_type"]] += 1

    # Counted directly rather than derived from len(clusters). A content key
    # that chained into a grounded component is named by its authority URI, so
    # it is no longer a project-local entity — subtracting the cluster count
    # moved 28 entities to the wrong side of the split.
    grounded_entities: set = set()
    local_entities: set = set()
    # One record per entity, grounded or not. The three reports are views of
    # this: --linked-report is what the authorities caught (a precision check),
    # --gap-report what they missed (the coverage gap), --entity-report both.
    entities: Dict[str, dict] = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gmba_cache: dict = {}
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            res = r["_res"]
            role, domain = split_entity_type(r["entity_type"])
            eid = _entity_of({**r, "_res": res, "_sig": r.get("_sig")})
            authority_uri = (comp_uri.get(comp[r["_sig"]])
                             if r.get("_sig") is not None else None)
            source = (res.match.source if res.outcome is Outcome.LINKED
                      else ("authority" if authority_uri else
                            ("cluster" if eid else None)))
            if eid:
                (grounded_entities if authority_uri else local_entities).add(eid)
            if eid:
                e = entities.setdefault(eid, {
                    "entity_type": r["entity_type"], "role": role, "domain": domain,
                    "uri": authority_uri, "grounded": bool(authority_uri),
                    "curie": None, "label": None, "source": None,
                    "scope": None, "surface": Counter(), "docs": set(),
                    "via_singular": 0,
                })
                e["surface"][r["text"]] += 1
                e["docs"].add(r["doc_id"])
                e["via_singular"] += int(r["concept_source"] == "singular")
                # A mention that reached this entity by chaining carries no
                # Match of its own; take the naming details from one that did.
                if res.outcome is Outcome.LINKED and res.match and not e["curie"]:
                    e["curie"] = res.match.curie or res.match.uri
                    e["label"] = res.match.label
                    e["source"] = res.match.source
                    e["scope"] = res.match.scope
            fh.write(json.dumps({
                "mention_id": r["mention_id"],
                "source_file": r["source_file"],
                "uid": r["uid"],
                "uid_occurrence": r["uid_occurrence"],
                "split_from": r.get("split_from"),
                "part_index": r.get("part_index"),
                "split_into": r.get("split_into"),
                "doc_id": r["doc_id"],
                "sent_index": r["sent_index"],
                "start_char": r["start_char"],
                "end_char": r["end_char"],
                "text": r["text"],
                "concept_text": r["concept_text"],
                "concept_text_scope": r.get("concept_text_scope"),
                "concept_text_used": r["concept_source"].startswith("concept_text:"),
                "concept_text_tool_prefix": r.get("concept_text_tool_prefix") or None,
                "canonical_text": r["canonical_text"],
                "concept_source": r["concept_source"],
                "entity_type": r["entity_type"],
                "entity_role": role,
                "entity_domain": domain,
                "surface_key": "+".join(surface_key(r["canonical_text"])) or None,
                "entity_types": sorted(entity_labels.get(eid, ())) or None,
                "entity_id": eid,
                "entity_aliases": _aliases_of(r) if eid else None,
                "authority_uri": authority_uri,
                # The tier of authority_uri (match.TIER_ORDER): "primary" for the
                # core authorities, else the vocabulary consulted after them.
                "authority_tier": (TIER_ORDER[uri_tier[authority_uri]]
                                   if authority_uri in uri_tier else None),
                "entity_label": res.match.label if res.match else (
                    clusters[eid].label if eid and eid in clusters else None),
                "entity_source": source,
                "outcome": res.outcome.value,
                "decided_by": res.decided_by if res.outcome is Outcome.LINKED else (
                    "cluster" if eid else None),
                "reason": res.reason or None,
                "n_candidates": len(res.candidates) or None,
                # Who the mention could be, for an ambiguous one: the graph
                # turns an ambiguous place name into a meta-node linked to
                # each of these ("Kilimanjaro" -> the mountain, the region).
                "candidates": _candidates(res) if eid is None
                and res.outcome is Outcome.AMBIGUOUS else None,
                # The mountain range in GMBA, with its parent ranges.
                "gmba": gmba_link(d, authority_uri, gmba_cache),
            }, ensure_ascii=False) + "\n")

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_version": _code_version(),
        "normalizer_version": NORMALIZER_VERSION,
        "wordnet_available": wordnet_guard.available(),
        "inputs": [str(p) for p in inputs],
        "dictionary": d.provenance(),
        "counts": dict(stats),
        "n_mentions": len(rows),
        "reused_uids_in_input": reused_uids,
        "spans_split": n_split,
        "grounded_via_singular": n_singular,
        "grounded_via_abbreviation": n_abbrev,
        "splitter_model": (splitter.model if splitter and splitter.available else None),
        "concept_text": dict(concept_stats),
        "n_entities": len(grounded_entities) + len(local_entities),
        "n_entities_from_authorities": len(grounded_entities),
        "n_entities_project_local": len(local_entities),
        # Components that joined several content keys or URIs: the entities
        # whose id can change as the corpus grows (see entity_aliases).
        "n_entities_merged": sum(1 for c, k in comp_keys.items()
                                 if len(k) > 1 or len(comp_uris.get(c, ())) > 1),
        # Content keys minted for unresolved mentions. Larger than
        # n_entities_project_local by however many chained into a grounded
        # component; the gap report lists only the ones that stayed unresolved.
        "n_unresolved_clusters": len(clusters),
        "gmba_ranges": sum(1 for v in gmba_cache.values() if v),
        "gmba_crosswalks": sum(1 for v in gmba_cache.values() if v and v["crosswalk"]),
    }
    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n",
                         encoding="utf-8")

    print(f"\nwrote {args.out}  ({len(rows):,} mentions)")
    print(f"      {meta_path}")
    if n_split:
        print(f"  coordination: {n_split} spans split into parts "
              f"({splitter.model})")
    if n_abbrev:
        print(f"  abbreviation: {n_abbrev:,} mention(s) grounded after writing out "
              f"place-name abbreviations (Mt. -> Mount, Mts. -> Mountains)")
    if n_singular:
        print(f"  singular:     {n_singular:,} mention(s) grounded via their "
              f"singular after matching nothing")
    used = sum(v for k, v in concept_stats.items() if k.startswith("concept_text:"))
    external = concept_stats["concept_text:external"]
    n_offered = sum(1 for r in rows if r.get("concept_text"))
    if n_offered:
        n_prefix = sum(1 for r in rows if r.get("concept_text_tool_prefix"))
        print(f"  concept_text: {n_offered:,} recorded, {used:,} used after the "
              f"span matched nothing ({external:,} of those absent from the "
              f"text); {n_prefix:,} had the tool's \"x \" prefix removed")
    for k in ("linked", "ambiguous", "nil", "unrouted"):
        print(f"  {k:10s} {stats[k]:6,}  ({100*stats[k]/max(len(rows),1):4.1f}%)")
    print(f"\n  distinct entities: {len(grounded_entities) + len(local_entities):,}  "
          f"({len(grounded_entities):,} from authorities, "
          f"{len(local_entities):,} project-local)")
    print(f"  {len(rows) - stats['ambiguous']:,} mentions carry an entity_id; "
          f"{stats['ambiguous']:,} deliberately left unresolved")

    if args.gap_report:
        # Only the clusters that stayed unresolved. A key that chained into a
        # grounded component IS covered by an authority, so listing it here
        # would overstate the gap — and its minted id appears nowhere in the
        # table, since the component is named by its URI instead.
        ranked = [c for c in rank_by_document_frequency(clusters)
                  if c.entity_id in local_entities]
        args.gap_report.parent.mkdir(parents=True, exist_ok=True)
        with args.gap_report.open("w", encoding="utf-8") as fh:
            fh.write("doc_freq\tmentions\tentity_type\tlabel\tentity_id\tsurface_forms\n")
            for c in ranked:
                forms = "; ".join(f"{f}({n})" for f, n in c.surface_forms.most_common())
                fh.write(f"{c.doc_frequency}\t{c.n_mentions}\t{c.entity_type}\t"
                         f"{c.label}\t{c.entity_id}\t{forms}\n")
        grounded_after_chaining = len(clusters) - len(ranked)
        print(f"      {args.gap_report}  ({len(ranked):,} unresolved entities"
              + (f"; {grounded_after_chaining} more chained into a grounded one"
                 if grounded_after_chaining else "") + ")")

    # Document frequency first, then mentions, then the id: the same total
    # ordering for every report, so they read as one set and each is
    # byte-reproducible.
    def _ranked(items):
        return sorted(items, key=lambda kv: (-len(kv[1]["docs"]),
                                             -sum(kv[1]["surface"].values()), kv[0]))

    if args.entity_report:
        args.entity_report.parent.mkdir(parents=True, exist_ok=True)
        with args.entity_report.open("w", encoding="utf-8") as fh:
            fh.write("status\tdoc_freq\tmentions\tentity_type\trole\tdomain\tconcept"
                     "\tcurie\tsource\tscope\tvia_singular\tentity_id\tauthority_uri"
                     "\tsurface_forms\n")
            for eid, e in _ranked(entities.items()):
                forms = "; ".join(f"{f}({n})" for f, n in e["surface"].most_common())
                # A project-local entity has no authority label; its cluster
                # label — the commonest surface form — is the readable name.
                name = e["label"] or (clusters[eid].label if eid in clusters else "")
                fh.write(f"{'grounded' if e['grounded'] else 'project_local'}\t"
                         f"{len(e['docs'])}\t{sum(e['surface'].values())}\t"
                         f"{e['entity_type']}\t{e['role']}\t{e['domain'] or ''}\t{name}\t"
                         f"{e['curie'] or ''}\t{e['source'] or ''}\t{e['scope'] or ''}\t"
                         f"{e['via_singular']}\t{eid}\t{e['uri'] or ''}\t{forms}\n")
        n_g = sum(1 for e in entities.values() if e["grounded"])
        print(f"      {args.entity_report}  ({len(entities):,} entities: "
              f"{n_g:,} grounded, {len(entities)-n_g:,} project-local)")

    if args.linked_report:
        order = _ranked([(k, v) for k, v in entities.items() if v["grounded"]])
        args.linked_report.parent.mkdir(parents=True, exist_ok=True)
        with args.linked_report.open("w", encoding="utf-8") as fh:
            fh.write("doc_freq\tmentions\tentity_type\tconcept\tcurie\tsource"
                     "\tscope\tvia_singular\tentity_id\tauthority_uri"
                     "\tsurface_forms\n")
            for eid, e in order:
                forms = "; ".join(f"{f}({n})" for f, n in e["surface"].most_common())
                fh.write(f"{len(e['docs'])}\t{sum(e['surface'].values())}\t"
                         f"{e['entity_type']}\t{e['label'] or ''}\t{e['curie'] or ''}\t"
                         f"{e['source'] or ''}\t{e['scope'] or ''}\t"
                         f"{e['via_singular']}\t{eid}\t{e['uri']}\t{forms}\n")
        by_source = Counter(e["source"] for _, e in order)
        print(f"      {args.linked_report}  ({len(order):,} grounded entities: "
              + ", ".join(f"{n} {s}" for s, n in by_source.most_common()) + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
