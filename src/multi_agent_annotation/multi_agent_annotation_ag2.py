"""
Multi-agent annotation system for biodiversity entity & relation extraction.
Built on AG2 (formerly AutoGen).

Install:
    pip install "ag2[openai]"

Architecture:
    Agent 1 (Annotator)  – labels entities/relations following the guideline.
    Agent 2 (Critic)     – reviews labels, finds violations, proposes fixes.
    Agent 3 (Adjudicator)– resolves disagreements, produces final labels.

All three agents share registered tools:
    - schema_lookup      : validate (entity_type, entity_type) → allowed relations
    - guideline_search   : retrieve relevant sections from the labelling guideline
    - lookup_precedent   : look up adjudicated decisions from earlier sentences this batch (CoNLL only)
    - list_entity_types  : list all valid entity types from the schema
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import logging
import math
import os
import random
import re
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Annotated, Callable, Dict, List, NamedTuple, Optional, Tuple, Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from prompts import _annotator_system_msg, _critic_system_msg, _critic_system_msg_strict, _adjudicator_system_msg, _build_guideline_summary, LOW_CONFIDENCE_THRESHOLD
from prompts import _annotator_system_msg_coldstart, _critic_system_msg_coldstart, _adjudicator_system_msg_coldstart
import prompts as _prompts_mobiko
import prompts_conll as _prompts_conll

# Label and text normalisation live in one leaf module shared with the eval
# stack, so the pipeline's emit-time canonicaliser and the scorers cannot
# disagree about what a label is. _ALL_ENTITY_TYPES is mutated in place here.
from label_norm import (  # noqa: F401
    canonicalize_entity_type,
    canonicalize_relation_type,
    canonicalize_relation_property,
    NO_PROPERTY,
    RELATION_PROPERTIES,
    off_schema_label_report,
    off_schema_relation_report,
    off_schema_property_report,
    reset_off_schema_labels,
    reset_off_schema_relations,
    normalize_text,
    _ALL_ENTITY_TYPES,
    _ALL_RELATION_TYPES,
    _ENTITY_TYPE_ALIASES,
    _FALLBACK_ENTITY_TYPES,
    _OFF_SCHEMA_LABELS,
    _OFF_SCHEMA_RELATIONS,
)

# The MoBiKo prompts are domain-specific well beyond the schema string (role
# framing, inlined relation vocabulary, MoBiKo span-boundary conventions, worked
# biodiversity examples), so a second corpus needs a parallel module rather than a
# flag. Both expose the same names; PROMPT_MODULES selects between them.
PROMPT_MODULES = {"mobiko": _prompts_mobiko, "conll": _prompts_conll}

# Optional dependency-parser relation-candidate net (Option A). Imported lazily
# — the module itself only loads spaCy when a hinter is actually constructed, so
# importing it here is cheap and safe even when the feature is off.
try:
    from dependency_relations import DependencyRelationHinter
except ImportError:  # when imported as a package (src.multi_agent_annotation.*)
    try:
        from src.multi_agent_annotation.dependency_relations import DependencyRelationHinter
    except ImportError:
        DependencyRelationHinter = None  # feature unavailable; guarded at use sites

from autogen import (
    ConversableAgent,
    GroupChat,
    GroupChatManager,
    LLMConfig,
    register_function,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# vLLM reasoning-parser compatibility patch
# ─────────────────────────────────────────────────────────────
# When vLLM serves Qwen3 with a reasoning parser enabled, it puts the thinking
# tokens into choice.message.reasoning_content and leaves choice.message.content
# as None.  Autogen's standard OpenAI client never reads reasoning_content, so
# it produces a None-content message that fails autogen's send-validation.
# This patch falls back to reasoning_content (stripped of <think> tags) when
# content is None, keeping thinking mode active without breaking the pipeline.
def _patch_autogen_for_reasoning_content() -> None:
    from autogen.oai.client import OpenAIClient

    _orig = OpenAIClient.message_retrieval

    def _patched(self, response):
        results = _orig(self, response)
        patched = []
        for item in results:
            if isinstance(item, str) and not item:
                # Empty string — check raw choice for reasoning_content
                choices = getattr(response, "choices", [])
                idx = len(patched)
                if idx < len(choices):
                    rc = getattr(choices[idx].message, "reasoning_content", None)
                    if rc:
                        item = re.sub(r"<think>.*?</think>", "", rc, flags=re.DOTALL).strip()
            patched.append(item)
        return patched

    OpenAIClient.message_retrieval = _patched


_patch_autogen_for_reasoning_content()


# ─────────────────────────────────────────────────────────────
# Streaming logprob capture
# ─────────────────────────────────────────────────────────────
# AG2's streaming reconstruction discards per-chunk logprobs (it rebuilds the
# response with logprobs=None), so token-probability data never reaches the
# pipeline even when the server streams it. We keep stream=True (required for
# this gateway) and instead tee the chunk stream: a thin wrapper around the
# OpenAI SDK's chat.completions.create yields the exact same chunks to AG2
# while accumulating each chunk's content-token logprobs into a per-thread
# buffer. Nothing about AG2's behaviour changes; we just observe the data it
# throws away. Request logprobs via build_llm_config(..., logprobs=True,
# top_logprobs=N) — top_logprobs adds the per-position candidate distribution
# needed for predictive ENTROPY (the chosen-token logprob saturates to ~0 under
# constrained/tool_choice decoding, so it carries little uncertainty; entropy
# over the candidate types does).
# Module-global (NOT thread-local): AG2 may run the streaming completion on a
# worker thread while _run_agent_turn reads the buffer on the main thread, so a
# thread-local would come back empty. annotate_batch is sequential, so a shared
# global has no concurrency hazard. Mutated in place (.clear()/.append()) so the
# same list object stays visible across threads.
# Each captured stream stores its content tokens as TokenLP(token, logprob, top)
# entries, so we can compute a whole-generation mean logprob/entropy and a
# per-entity, label-token mean/entropy (aligning to entity_type values).


class TokenLP(NamedTuple):
    """One streamed content token: the chosen text + its logprob, plus the top-k
    candidate (token, logprob) distribution at that position. ``top`` is empty
    when the server did not return top_logprobs."""
    token: str
    logprob: float
    top: List[Tuple[str, float]]


def _token_entropy(top: List[Tuple[str, float]]) -> Optional[float]:
    """
    Shannon entropy (nats) of the next-token distribution from the returned top-k
    candidates. Tail mass not in the top-k is lumped into a single residual
    bucket (a lower bound on the true tail contribution). None if no candidates.
    """
    if not top:
        return None
    ps = [math.exp(lp) for _, lp in top if lp is not None]
    if not ps:
        return None
    h = -sum(p * math.log(p) for p in ps if p > 0.0)
    residual = 1.0 - sum(ps)
    if residual > 1e-9:
        h -= residual * math.log(residual)
    return h


_LOGPROB_STREAMS: List[List[TokenLP]] = []

# Token usage read straight off the API response, one entry per create() call.
#
# WHY NOT AG2's chat.cost. The pipeline runs stream=True to capture logprobs,
# and an OpenAI-compatible API sends NO usage block at all on a streamed
# response unless stream_options.include_usage is requested. AG2 therefore had
# nothing to account and reported prompt_tokens=0, completion_tokens=0 for every
# RCP-routed model — DeepSeek, Kimi and GPT-OSS across all 17 archived runs.
# Only the vLLM-served Qwen reported anything, because that gateway sends usage
# regardless. Cost per sentence was consequently measurable for exactly one of
# four models, which is not enough to claim anything about the cost of
# deliberation.
#
# Reading usage from the response directly also removes the dependency on AG2
# recognising the model in its price table, which no new endpoint will be in.
_USAGE_RECORDS: List[Dict[str, int]] = []

# Endpoints that rejected stream_options. Some gateways 400 on unknown body
# fields, and a hard failure here would take down the whole run for the sake of
# an accounting field, so the first rejection is remembered and the parameter is
# dropped for that base_url from then on.
_NO_STREAM_OPTIONS: set = set()


def _logprob_streams() -> List[List[TokenLP]]:
    return _LOGPROB_STREAMS


def _usage_records() -> List[Dict[str, int]]:
    return _USAGE_RECORDS


def reset_logprob_capture() -> None:
    """Clear the capture buffers; call before a turn whose logprobs you want."""
    _LOGPROB_STREAMS.clear()
    _USAGE_RECORDS.clear()


def captured_usage() -> Optional[Dict[str, int]]:
    """Sum the usage blocks the API reported during the current turn.

    None if the API reported none, which is the signal to fall back rather than
    to record a confident zero — a zero and an unknown are different facts and
    conflating them is what hid the missing accounting for months.
    """
    if not _USAGE_RECORDS:
        return None
    prompt = sum(u.get("prompt_tokens", 0) for u in _USAGE_RECORDS)
    completion = sum(u.get("completion_tokens", 0) for u in _USAGE_RECORDS)
    if prompt == 0 and completion == 0:
        return None
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion}


def streamed_completion_tokens() -> Optional[int]:
    """Exact completion-token count from the captured logprob streams.

    Last-resort accounting: every generated token passes through the logprob
    tee, so counting them gives the completion length exactly even on a gateway
    that reports no usage at all. Says nothing about prompt tokens.
    """
    n = sum(len(toks) for toks in _LOGPROB_STREAMS)
    return n or None


def _last_content_stream() -> Optional[List[TokenLP]]:
    """Tokens of the most recent streamed generation that emitted any tokens."""
    for toks in reversed(_logprob_streams()):
        if toks:
            return toks
    return None


def last_content_mean_logprob() -> Optional[float]:
    """
    Mean per-token logprob over the most recent streamed generation that emitted
    tokens (the JSON answer). Returns None if no logprobs were captured.
    """
    toks = _last_content_stream()
    if not toks:
        return None
    return sum(t.logprob for t in toks) / len(toks)


def last_content_mean_entropy() -> Optional[float]:
    """
    Mean per-token predictive entropy (nats) over the most recent streamed
    generation, using each position's top-k candidate distribution. Returns None
    if top_logprobs were unavailable (no token yielded a candidate distribution).
    """
    toks = _last_content_stream()
    if not toks:
        return None
    ents = [e for e in (_token_entropy(t.top) for t in toks) if e is not None]
    if not ents:
        return None
    return sum(ents) / len(ents)


def last_content_token_logprobs() -> Optional[List[TokenLP]]:
    """The captured TokenLP entries of the last content-bearing generation."""
    return _last_content_stream()


def _patch_openai_for_streaming_logprobs() -> None:
    try:
        from openai.resources.chat.completions import Completions
    except Exception as exc:  # SDK shape changed / not installed — capture is a no-op
        logger.warning("Streaming logprob capture disabled (openai import failed): %s", exc)
        return

    if getattr(Completions, "_mobiko_logprob_patched", False):
        return

    _orig_create = Completions.create

    def _patched_create(self, *args, **kwargs):
        if not kwargs.get("stream"):
            resp = _orig_create(self, *args, **kwargs)
            # A non-streamed response carries usage natively; take it.
            try:
                u = getattr(resp, "usage", None)
                if u is not None:
                    _usage_records().append(
                        {"prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                         "completion_tokens": getattr(u, "completion_tokens", 0) or 0})
            except Exception:
                pass
            return resp  # non-streaming responses keep logprobs natively

        # Ask for the usage block. A streamed OpenAI-compatible response omits
        # usage entirely without this, which is why every RCP-routed model
        # reported zero tokens. Sent per call rather than baked into the
        # LLMConfig so a gateway that rejects it can be detected and excused
        # here, instead of failing the run.
        base = str(getattr(getattr(self, "_client", None), "base_url", "")) or "?"
        want_usage = base not in _NO_STREAM_OPTIONS and "stream_options" not in kwargs
        if want_usage:
            try:
                resp = _orig_create(self, *args,
                                    **{**kwargs,
                                       "stream_options": {"include_usage": True}})
            except Exception as exc:
                # ONLY a request-level rejection means the gateway does not
                # understand stream_options. Catching everything here meant a
                # transient DNS or connection failure permanently disabled usage
                # requests for that endpoint — silently degrading every later
                # call in the run to tier-3 accounting, which is exactly the kind
                # of invisible degradation this three-tier scheme exists to
                # remove. A connection error is re-raised so the caller's own
                # retry sees it.
                _rejected = type(exc).__name__ in (
                    "BadRequestError", "UnprocessableEntityError", "TypeError")
                if not _rejected:
                    raise
                _NO_STREAM_OPTIONS.add(base)
                logger.warning(
                    "stream_options.include_usage rejected by %s (%s: %s); token "
                    "accounting for this endpoint falls back to counting "
                    "streamed tokens.", base, type(exc).__name__, exc)
                resp = _orig_create(self, *args, **kwargs)
        else:
            resp = _orig_create(self, *args, **kwargs)

        tokens: List[TokenLP] = []
        _logprob_streams().append(tokens)

        def _tee():
            # Some OpenAI-compatible gateways (EPFL RCP / vLLM, e.g. serving
            # Kimi-K2.7) emit the real finish_reason on one chunk and then send
            # an extra trailing chunk that still carries `choices` but with
            # finish_reason=None. AG2 reassembles streams last-write-wins
            # (finish_reasons[idx] = choice.finish_reason on every chunk, see
            # autogen/oai/client.py) and then builds a strict OpenAI `Choice`,
            # which rejects finish_reason=None with a pydantic literal_error —
            # surfacing to the caller as an opaque failure. Carry the last
            # non-null finish_reason forward per choice index so a trailing None
            # cannot clobber it, keeping stream=True working for every role.
            last_finish: Dict[int, Any] = {}
            for chunk in resp:
                try:
                    # With include_usage the gateway sends a final chunk whose
                    # `usage` is populated (and whose `choices` is usually
                    # empty), so this must be read on every chunk rather than
                    # only on ones that carry content.
                    _u = getattr(chunk, "usage", None)
                    if _u is not None:
                        _usage_records().append(
                            {"prompt_tokens": getattr(_u, "prompt_tokens", 0) or 0,
                             "completion_tokens": getattr(_u, "completion_tokens", 0) or 0})
                except Exception:
                    pass
                try:
                    for choice in (getattr(chunk, "choices", None) or []):
                        idx = getattr(choice, "index", 0)
                        fr = getattr(choice, "finish_reason", None)
                        if fr is not None:
                            last_finish[idx] = fr
                        elif last_finish.get(idx) is not None:
                            try:
                                choice.finish_reason = last_finish[idx]
                            except Exception:
                                pass  # field not assignable on this SDK shape
                        lp = getattr(choice, "logprobs", None)
                        content = getattr(lp, "content", None) if lp else None
                        for tok in (content or []):
                            if getattr(tok, "logprob", None) is not None:
                                top = [
                                    (getattr(c, "token", "") or "", c.logprob)
                                    for c in (getattr(tok, "top_logprobs", None) or [])
                                    if getattr(c, "logprob", None) is not None
                                ]
                                tokens.append(TokenLP(
                                    getattr(tok, "token", "") or "", tok.logprob, top))
                except Exception:
                    pass  # never let capture break the actual generation
                yield chunk

        return _tee()

    Completions.create = _patched_create
    Completions._mobiko_logprob_patched = True


_patch_openai_for_streaming_logprobs()


# ─────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
# Entity-type canonicalisation, applied where labels are BORN
# ─────────────────────────────────────────────────────────────
# Models drift on label FORMATTING far more than on label CONTENT: they emit
# BIOTIC_ENTITY, "BIOTIC  ENTITY", "biotic entity". Every such variant scores 0
# against gold — worth up to 0.035 strict F1, enough to flip a human-parity
# verdict — and it has been repaired by hand, per file, three times.
#
# Fixing it here rather than per file works because every label in the pipeline
# is born inside one of the pydantic models below. Attaching the validator to
# each of them covers all construction paths at once: annotator JSON, critic
# proposals, adjudicator output, precedent reuse, and relation endpoints.

# canonicalize_entity_type / off_schema_label_report / the alias table now
# live in label_norm.py and are imported above.


def _canonicalize_label_field(value):
    """Shared pydantic validator body for any label-bearing string field."""
    return canonicalize_entity_type(value) if isinstance(value, str) else value


# The one value the deliberation loop reads as "delete this annotation"
# (_disagreement_matches_relation compares against it). Models improvise their own
# verdicts — REMOVE, REMOVE_SPAN, none, "IGNORE / not annotated" — and every one of
# those silently failed to delete anything before they were mapped here.
REMOVAL_SENTINEL = "invalid"

_REMOVAL_VERDICTS = {
    "INVALID", "REMOVE", "REMOVE SPAN", "REMOVE ANNOTATION", "DELETE", "DROP",
    "NONE", "NO LABEL", "NOT ANNOTATED", "IGNORE", "IGNORE NOT ANNOTATED",
}


def _canonicalize_disagreement_label_field(value):
    """Validator for the Critic's annotator_label / proposed_label.

    These two fields are POLYMORPHIC — the Critic disputes entity types, relation
    labels and whole annotations through the same pair of strings — so running the
    entity canonicaliser over them unconditionally reports the other two kinds as
    off-schema entity types. On one 5-sentence run that produced 78 warnings, 74 of
    which described correct Critic behaviour.

    Resolution order: entity type, then relation name, then relation PROPERTY,
    then a removal verdict (mapped onto REMOVAL_SENTINEL so the deletion path
    actually fires). Only a value that is none of those is counted as
    off-schema, and it is counted against the entity vocabulary because that is
    what the field usually holds.

    The property check comes before the removal verdicts on purpose. A Critic
    disputing a relation's property writes "Negation", or NO_PROPERTY to say the
    relation should carry none — and must never be read as a request to delete
    the relation, which is what "none" means in this field.
    """
    if not isinstance(value, str):
        return value

    as_entity = canonicalize_entity_type(value, record_off_schema=False)
    if as_entity in _ALL_ENTITY_TYPES:
        return as_entity

    as_relation = canonicalize_relation_type(value, record_off_schema=False)
    if as_relation in _ALL_RELATION_TYPES:
        return as_relation

    if re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").upper() == NO_PROPERTY.upper():
        return NO_PROPERTY
    as_property = canonicalize_relation_property(value, record_off_schema=False)
    if as_property in RELATION_PROPERTIES:
        return as_property

    # Strip punctuation so "IGNORE / not annotated" reaches the verdict set.
    flat = re.sub(r"[^A-Z0-9 ]+", " ", as_entity)
    flat = re.sub(r"\s+", " ", flat).strip()
    if flat in _REMOVAL_VERDICTS:
        return REMOVAL_SENTINEL

    return canonicalize_entity_type(value)


def _canonicalize_property_field(value):
    """Pydantic validator body for a relation's ``property``: "" or one value,
    spelled as the annotation page spells it (label_norm.RELATION_PROPERTIES)."""
    return canonicalize_relation_property(value) if isinstance(value, str) else ""


def _canonicalize_relation_field(value):
    """Shared pydantic validator body for any relation-label string field.

    Same emit-time repair as the entity validator, for the other vocabulary:
    relation names are underscore-joined, and the guide is the closed set.
    Attached to every model that carries one, so no construction path — annotator
    JSON, critic proposal, adjudicator output, precedent reuse — can bypass it.
    """
    return canonicalize_relation_type(value) if isinstance(value, str) else value


class EntityAnnotation(BaseModel):
    text: str
    entity_type: str
    # A mention id unique within the sentence ("e1", "e2", ...). Two mentions
    # of the same words are two entities, told apart only by this: one implied
    # "elevation" per site when a sentence gives the elevation of two sites
    # (decided with the annotators, 3 Nov 2026). Relations name their arguments
    # by it. None on output from before ids existed, which then falls back to
    # the text.
    id: Optional[str] = None
    start: Optional[int] = None
    end: Optional[int] = None
    guideline_step: Optional[str] = None
    # Verbatim rule text from the guideline that justifies this type (set by the
    # rule-grounding requirement in the Annotator prompt). Optional so older /
    # malformed outputs still parse, but the prompt requires it.
    guideline_rule: Optional[str] = None
    confidence: Optional[float] = None
    reasoning: Optional[str] = None

    _canon_entity_type = field_validator("entity_type")(_canonicalize_label_field)


_ENTITY_TYPE_VALUE_RE = re.compile(r'"entity_type"\s*:\s*"([^"]*)"')


def _label_value_re(key: str) -> "re.Pattern":
    """Regex for the VALUES of one JSON label field.

    Anchored on the opening quote, so ``"label"`` does not also match
    ``"annotator_label"`` or ``"proposed_label"`` — which matters, because the
    Critic emits all three in the same object.
    """
    return re.compile(r'"' + re.escape(key) + r'"\s*:\s*"([^"]*)"')


def _token_char_spans(tokens: List["TokenLP"]):
    """Reconstruct the generated text, with each token's char span kept."""
    spans, pos, parts = [], 0, []
    for t in tokens:
        start = pos
        pos += len(t.token)
        parts.append(t.token)
        spans.append((start, pos, t.logprob, t.top))
    return "".join(parts), spans


def _label_token_stats(spans, vstart: int, vend: int) -> Dict[str, Any]:
    """Logprob/entropy of the tokens covering one label value's char range."""
    val_toks = [(lp, top) for (st, en, lp, top) in spans if en > vstart and st < vend]
    lps = [lp for lp, _ in val_toks]
    mean_lp = (sum(lps) / len(lps)) if lps else None
    ent_top = [(h, top) for h, top in
               ((_token_entropy(top), top) for _, top in val_toks) if h is not None]
    mean_ent = max_ent = None
    top_alts = None
    if ent_top:
        hs = [h for h, _ in ent_top]
        mean_ent = sum(hs) / len(hs)
        max_ent, max_top = max(ent_top, key=lambda x: x[0])
        top_alts = [(tk, round(math.exp(clp), 4)) for tk, clp in
                    sorted(max_top, key=lambda c: c[1], reverse=True)[:3]]
    return {"type_mean_logprob": mean_lp, "type_mean_entropy": mean_ent,
            "type_max_entropy": max_ent, "type_top_alternatives": top_alts}


def _per_label_logprobs(
    tokens: List["TokenLP"],
    items: List[Any],
    value_key: str,
    text_attr: str,
    role: str,
) -> List[Dict[str, Any]]:
    """Align streamed tokens to the i-th ``"<value_key>": "..."`` occurrence.

    The same positional trick ``_per_entity_type_logprobs`` uses, generalised to
    the Critic's schema, which carries its type decisions under three different
    keys (``label`` on agreements, ``proposed_label`` on disagreements,
    ``entity_type`` on missing annotations). Searching per key keeps the mapping
    valid regardless of the order the model emits the top-level arrays in, since
    only within-array order has to hold.

    ``role`` marks which bucket an item came from, because a Critic that
    *agreed* and a Critic that *proposed a different label* are different acts
    and must not be pooled without saying so.
    """
    if not tokens or not items:
        return []
    full, spans = _token_char_spans(tokens)
    matches = list(_label_value_re(value_key).finditer(full))
    out = []
    for i, item in enumerate(items):
        stats = ({"type_mean_logprob": None, "type_mean_entropy": None,
                  "type_max_entropy": None, "type_top_alternatives": None}
                 if i >= len(matches)
                 else _label_token_stats(spans, matches[i].start(1), matches[i].end(1)))
        out.append({
            "text": getattr(item, text_attr, "") or "",
            "entity_type": getattr(item, value_key, "") or "",
            "role": role,
            **stats,
        })
    return out


def _per_critic_label_logprobs(
    tokens: List["TokenLP"], parsed: "CriticOutput",
) -> List[Dict[str, Any]]:
    """Per-span token uncertainty for every type decision the Critic made.

    Covers agreements as well as disputes deliberately. Scoring only the spans
    the Critic argued about would condition on the outcome: the PRESENCE of a
    value would already encode the Critic's verdict, and any correlation with
    human disagreement would be partly that artefact rather than a measurement.
    """
    return (
        _per_label_logprobs(tokens, parsed.agreements, "label", "target", "agreement")
        + _per_label_logprobs(tokens, parsed.disagreements, "proposed_label",
                              "target", "disagreement")
        + _per_label_logprobs(tokens, parsed.missing_annotations, "entity_type",
                              "text", "missing")
    )


def _per_entity_type_logprobs(
    tokens: List["TokenLP"],
    entities: List["EntityAnnotation"],
) -> List[Dict[str, Any]]:
    """
    Align streamed output tokens to each entity's entity_type VALUE and return,
    per entity (in JSON order), token-probability uncertainty over that value:

      type_mean_logprob      mean logprob of the value's chosen tokens. SATURATES
                             to ~0 under constrained/tool_choice decoding — kept
                             for back-compat / the H1' baseline.
      type_mean_entropy      mean predictive entropy (nats) over the value's
                             tokens, from each position's top-k candidates. The
                             informative signal: high when a competing type was
                             plausible. None if top_logprobs were unavailable.
      type_max_entropy       entropy of the single most-uncertain value token
                             (usually the type-discriminating one).
      type_top_alternatives  top candidate (token, prob) list at that most-
                             uncertain token, for inspection.

    The i-th ``"entity_type": "..."`` occurrence in the generated JSON is matched
    to the i-th entity (the parser preserves array order). Per-entity fields are
    None when the value's tokens could not be located.
    """
    if not tokens or not entities:
        return []
    # Reconstruct the generated text while recording each token's char span,
    # logprob, and candidate distribution.
    spans: List[Tuple[int, int, float, List[Tuple[str, float]]]] = []
    pos = 0
    parts: List[str] = []
    for t in tokens:
        start = pos
        pos += len(t.token)
        parts.append(t.token)
        spans.append((start, pos, t.logprob, t.top))
    full = "".join(parts)

    matches = list(_ENTITY_TYPE_VALUE_RE.finditer(full))
    out: List[Dict[str, Any]] = []
    for i, ent in enumerate(entities):
        mean_lp: Optional[float] = None
        mean_ent: Optional[float] = None
        max_ent: Optional[float] = None
        top_alts: Optional[List[Tuple[str, float]]] = None
        if i < len(matches):
            vstart, vend = matches[i].start(1), matches[i].end(1)
            val_toks = [(lp, top) for (s, e, lp, top) in spans if e > vstart and s < vend]
            lps = [lp for lp, _ in val_toks]
            if lps:
                mean_lp = sum(lps) / len(lps)
            ent_top = [(_token_entropy(top), top) for _, top in val_toks]
            ent_top = [(h, top) for h, top in ent_top if h is not None]
            if ent_top:
                hs = [h for h, _ in ent_top]
                mean_ent = sum(hs) / len(hs)
                max_ent, max_top = max(ent_top, key=lambda x: x[0])
                top_alts = [(tk, round(math.exp(clp), 4)) for tk, clp in
                            sorted(max_top, key=lambda c: c[1], reverse=True)[:3]]
        out.append({
            "text": ent.text,
            "entity_type": ent.entity_type,
            "type_mean_logprob": mean_lp,
            "type_mean_entropy": mean_ent,
            "type_max_entropy": max_ent,
            "type_top_alternatives": top_alts,
        })
    return out


class RelationAnnotation(BaseModel):
    relation: str
    e1: EntityAnnotation
    e2: EntityAnnotation
    # A qualifier on the relation itself — "Negation" when the sentence says it
    # does NOT hold — in the annotation page's own field and vocabulary, so a
    # converted run and a human file mean the same thing by it. "" when unset.
    property: str = ""
    confidence: Optional[float] = None
    reasoning: Optional[str] = None

    _canon_relation = field_validator("relation")(_canonicalize_relation_field)
    _canon_property = field_validator("property", mode="before")(_canonicalize_property_field)


class DeliberationRecord(BaseModel):
    sentence: str
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    final_entities: List[EntityAnnotation] = Field(default_factory=list)
    final_relations: List[RelationAnnotation] = Field(default_factory=list)
    flagged_for_human_review: List[str] = Field(default_factory=list)
    agreement_score: Optional[float] = None
    rounds_used: int = 0
    adjudication_status: Optional[str] = None
    adjudication_audit: Dict[str, Any] = Field(default_factory=dict)
    token_usage: Dict[str, Any] = Field(default_factory=dict)
    # Mean per-token logprob of the Annotator's initial annotation generation.
    # Confidence baseline for H1' (pre-empts the "disagreement is just LLM
    # token uncertainty" objection). None if logprobs were unavailable.
    annotator_mean_logprob: Optional[float] = None
    # Mean per-token predictive ENTROPY (nats) over the Annotator's initial
    # generation, from each position's top-k candidates. Unlike the chosen-token
    # logprob (which saturates under constrained decoding), entropy reflects how
    # contested each token was. None if top_logprobs were unavailable.
    annotator_mean_entropy: Optional[float] = None
    # Per-entity label-token uncertainty for the initial annotation: one entry per
    # entity (JSON order) — {"text", "entity_type", "type_mean_logprob",
    # "type_mean_entropy", "type_max_entropy", "type_top_alternatives"}. Isolates
    # the entity_type value tokens; entropy fields are the informative signal.
    annotator_entity_logprobs: List[Dict[str, Any]] = Field(default_factory=list)

    # The Critic's and Adjudicator's own token probabilities on the SAME spans.
    # The Annotator's are a single-model signal available before any
    # deliberation happens; these are the only ones that can show the
    # deliberation itself carrying uncertainty information. Each entry is
    # tagged with the role that produced it (agreement / disagreement /
    # missing for the Critic), so the two acts are never pooled silently.
    critic_mean_logprob: Optional[float] = None
    critic_mean_entropy: Optional[float] = None
    critic_entity_logprobs: List[Dict[str, Any]] = Field(default_factory=list)
    adjudicator_mean_logprob: Optional[float] = None
    adjudicator_mean_entropy: Optional[float] = None
    adjudicator_entity_logprobs: List[Dict[str, Any]] = Field(default_factory=list)
    # Per-round agent output, WITH character offsets, as structured data.
    #
    # The deliberation used to be recoverable only by re-parsing raw JSON out of
    # `messages`, which carries no offsets — so every span-level evaluation fell
    # back to substring containment ("forest" matching "forest ecosystem"). That
    # understated the agent false-positive rate by roughly half, and understated
    # it most for short spans, which is where the effect being measured lives.
    #
    # These fields carry what the Annotator and Critic actually said in each
    # round, with offsets resolved by _span_occurrences, so analysis matches on
    # positions instead of guessing from text. `n_candidates` records how many
    # positions the span text matched: 1 is unambiguous, >1 means `start`/`end`
    # is one plausible choice among several and a cautious analysis should treat
    # the span as possibly-anywhere, 0 means the surface string is absent from
    # the sentence altogether — a hallucinated span form, and a signal worth
    # keeping rather than silently dropping.
    annotator_rounds: List[Dict[str, Any]] = Field(default_factory=list)
    critic_rounds: List[Dict[str, Any]] = Field(default_factory=list)
    # Everything the blind-pair pipeline produces that the review pipeline has
    # no equivalent for: the three independent annotations plus the Critic's
    # revision, the majority vote with its mention-by-mention decision record,
    # and the anonymisation maps. One field rather than many so a review-mode
    # record is untouched and the two designs never collide in one schema.
    blind_pair: Dict[str, Any] = Field(default_factory=dict)
    timing: Dict[str, Any] = Field(default_factory=dict)
    # Memory: which precedents the Annotator applied, which new ones were added
    precedents_applied: List[str] = Field(default_factory=list)   # span_text entries reused
    precedents_added: List[str] = Field(default_factory=list)     # new entries added to store
    # Provenance: what produced this record. Stamped PER RECORD, not per file,
    # because --resume appends to an existing output, so one file can legitimately
    # hold records written under different configs in different sessions — a
    # run-level sidecar would describe only the last invocation and silently
    # misrepresent the rest. See MultiAgentAnnotator._build_run_meta.
    run_meta: Dict[str, Any] = Field(default_factory=dict)


# ─────────────────────────────────────────────────────────────
# Agent output schemas
# ─────────────────────────────────────────────────────────────

class RelationFlat(BaseModel):
    """Flat relation format as output by LLM agents (e1_text/e1_type instead of nested model)."""
    relation: str
    e1_text: str
    e1_type: str
    e2_text: str
    e2_type: str
    # Which mention each argument is, by EntityAnnotation.id; the text alone
    # cannot say which of two "elevation" mentions is meant.
    e1_id: Optional[str] = None
    e2_id: Optional[str] = None
    # See RelationAnnotation.property. Defaults to "" so output from a run
    # without relation properties, or from a model that omits the key, parses.
    property: str = ""
    confidence: Optional[float] = None
    reasoning: Optional[str] = None

    _canon_endpoint_types = field_validator("e1_type", "e2_type")(
        _canonicalize_label_field)
    _canon_relation = field_validator("relation")(_canonicalize_relation_field)
    _canon_property = field_validator("property", mode="before")(_canonicalize_property_field)

    def describe(self) -> str:
        """`e1 RELATION e2`, plus the property when there is one — the form every
        audit line and agent-facing summary uses, so a negated relation is never
        printed as if it held."""
        prop = f" [{self.property}]" if self.property else ""
        return f"{self.e1_text} {self.relation} {self.e2_text}{prop}"

    def to_relation_annotation(self) -> RelationAnnotation:
        return RelationAnnotation(
            relation=self.relation,
            e1=EntityAnnotation(text=self.e1_text, entity_type=self.e1_type, id=self.e1_id),
            e2=EntityAnnotation(text=self.e2_text, entity_type=self.e2_type, id=self.e2_id),
            property=self.property,
            confidence=self.confidence,
            reasoning=self.reasoning,
        )


class AnnotatorOutput(BaseModel):
    entities: List[EntityAnnotation] = Field(default_factory=list)
    relations: List[RelationFlat] = Field(default_factory=list)
    uncertain_cases: List[str] = Field(default_factory=list)
    reasoning: str = ""


class CriticDisagreement(BaseModel):
    target: str = ""
    annotator_label: str = ""
    proposed_label: str = ""
    guideline_reference: str = ""
    severity: str = ""
    explanation: str = ""

    _canon_labels = field_validator("annotator_label", "proposed_label")(
        _canonicalize_disagreement_label_field)


class CriticMissingAnnotation(BaseModel):
    text: str = ""
    entity_type: str = ""
    guideline_step: str = ""
    reasoning: str = ""

    _canon_entity_type = field_validator("entity_type")(_canonicalize_label_field)


class AgreementItem(BaseModel):
    target: str = ""
    label: str = ""


class CriticOutput(BaseModel):
    agreements: List[AgreementItem] = Field(default_factory=list)
    disagreements: List[CriticDisagreement] = Field(default_factory=list)
    missing_annotations: List[CriticMissingAnnotation] = Field(default_factory=list)
    reasoning: str = ""


class DisagreementResolution(BaseModel):
    issue: str = ""
    decision: str = ""
    rationale: str = ""


class AdjudicatorOutput(BaseModel):
    final_entities: List[EntityAnnotation] = Field(default_factory=list)
    final_relations: List[RelationFlat] = Field(default_factory=list)
    disagreement_resolutions: List[DisagreementResolution] = Field(default_factory=list)
    flagged_for_human_review: List[str] = Field(default_factory=list)


class ConstrainedAdjudication(BaseModel):
    final_entities: List[EntityAnnotation] = Field(default_factory=list)
    final_relations: List[RelationFlat] = Field(default_factory=list)
    flagged_for_human_review: List[str] = Field(default_factory=list)
    status: str = "constrained"
    audit: Dict[str, Any] = Field(default_factory=dict)


class PrecedentEntry(BaseModel):
    """A single adjudicated entity-type decision stored for cross-sentence reuse."""
    span_text: str                          # normalized span text
    entity_type: str                        # decided entity type (canonicalised)
    rationale: str = ""                     # guideline rule / adjudicator reasoning
    confidence: float = 1.0
    source_sentence: str = ""              # sentence it came from (for traceability)
    times_applied: int = 0                 # incremented when the Annotator reuses it
    status: str = "authoritative"          # "authoritative" | "provisional"

    # A malformed label stored as a precedent would propagate to every later
    # sentence that reuses it, so canonicalise on the way in too.
    _canon_entity_type = field_validator("entity_type")(_canonicalize_label_field)


class RelationPrecedent(BaseModel):
    """A single adjudicated relation-type decision stored for cross-sentence reuse."""
    e1_type: str
    relation: str
    e2_type: str
    rationale: str = ""
    confidence: float = 1.0
    source_sentence: str = ""
    times_applied: int = 0

    _canon_relation = field_validator("relation")(_canonicalize_relation_field)
    _canon_endpoint_types = field_validator("e1_type", "e2_type")(
        _canonicalize_label_field)



ANNOTATOR_REQUIRED_KEYS = {"entities", "relations", "uncertain_cases", "reasoning"}
CRITIC_REQUIRED_KEYS = {"agreements", "disagreements", "missing_annotations", "reasoning"}
ADJUDICATOR_REQUIRED_KEYS = {
    "final_entities",
    "final_relations",
    "disagreement_resolutions",
    "flagged_for_human_review",
}


# ─────────────────────────────────────────────────────────────
# LLM config builders for SDSC endpoints
# ─────────────────────────────────────────────────────────────

# Single source of truth, shared with entity_extraction — see that module.
from src.resources_updated.model_endpoints import MODEL_ENDPOINTS  # noqa: E402,F401


# Asymmetric model allocation: Annotator/Critic handle high-volume grunt work
# on the cheaper local Qwen model; Adjudicator does the hard cross-transcript
# reasoning and benefits from a stronger model.
# Override at run-time without code changes: ADJUDICATOR_MODEL=gpt4o python ...
_DEFAULT_ADJUDICATOR_MODEL: str = os.getenv("ADJUDICATOR_MODEL", "qwen3-32B-vllm")

# Top-k candidate logprobs requested at each token position, for type-token
# predictive entropy. 0 (or empty) disables; OpenAI/vLLM cap is 20.
ANNOTATOR_TOP_LOGPROBS: Optional[int] = int(os.getenv("ANNOTATOR_TOP_LOGPROBS", "20")) or None

# The Critic and Adjudicator make type decisions too, and until now their token
# probabilities were simply never requested — the capture machinery is global,
# but only the Annotator's turn asked for logprobs and only its turn was
# harvested. That left the paper unable to ask whether DELIBERATION produces
# uncertainty a single model does not: every signal that predicts human
# disagreement came from the Annotator's first pass, which is a single-model
# signal. Default these on; set to 0 to disable per role.
CRITIC_TOP_LOGPROBS: Optional[int] = int(os.getenv("CRITIC_TOP_LOGPROBS", "20")) or None
ADJUDICATOR_TOP_LOGPROBS: Optional[int] = int(
    os.getenv("ADJUDICATOR_TOP_LOGPROBS", "20")) or None


def _env_enable_thinking() -> Optional[bool]:
    """Default reasoning ("thinking") toggle for reasoning-capable endpoints,
    from the RCP_ENABLE_THINKING env var. Returns None (leave the gateway
    default untouched) when unset; otherwise a bool. Set RCP_ENABLE_THINKING=0
    to turn thinking off for all RCP models without code changes."""
    val = os.getenv("RCP_ENABLE_THINKING")
    if val is None or val.strip() == "":
        return None
    return val.strip().lower() not in ("0", "false", "no", "off")


def build_llm_config(
    model_key: str,
    temperature: float = 0.3,
    timeout: int = 600,
    tool_choice: Optional[str] = None,
    logprobs: bool = False,
    top_logprobs: Optional[int] = None,
    enable_thinking: Optional[bool] = None,
    max_tokens: Optional[int] = None,
) -> LLMConfig:
    """
    Build an AG2 LLMConfig for one of the SDSC endpoints.
    AG2 wraps OpenAI-compatible APIs natively.

    tool_choice (optional): forwarded to the OpenAI-compatible API to control
    whether the model may/must emit tool calls. One of "auto" (default server
    behaviour — tools are optional), "required" (the model MUST emit a tool call
    on every turn), or "none" (tools disabled). When None, the key is omitted
    and the server default ("auto") applies.

    top_logprobs (optional, 0-20): when set, requests the per-position candidate
    distribution (implies logprobs=True) so the pipeline can compute type-token
    predictive entropy. Forwarded to the OpenAI-compatible API; if the gateway
    rejects it, set ANNOTATOR_TOP_LOGPROBS=0 to disable.

    max_tokens (optional): cap on completion tokens per response, forwarded to the
    OpenAI-compatible API. When None the key is omitted and the server default
    applies. Reasoning models (e.g. Kimi) spend a large share of the completion
    budget on the chain-of-thought before emitting the final answer, so the
    server default can truncate the answer mid-JSON — raise this for those
    endpoints. Note this bounds OUTPUT tokens, not the total context window.

    enable_thinking (optional): reasoning toggle for reasoning-capable vLLM
    endpoints (those flagged "reasoning" in MODEL_ENDPOINTS — currently the RCP
    Qwen3.x and Kimi models). False disables the separate chain-of-thought pass;
    True forces it on. When None, falls back to the RCP_ENABLE_THINKING env var
    (see _env_enable_thinking), and if that is also unset the gateway default is
    left untouched. Forwarded via the OpenAI SDK's extra_body as
    chat_template_kwargs — a top-level chat_template_kwargs kwarg is rejected by
    the SDK. Ignored for non-reasoning endpoints (e.g. the OpenAI API, which
    rejects unknown body fields). NOTE: on Kimi-K2.7 disabling thinking does not
    remove the reasoning — it merges the chain-of-thought inline into `content`
    instead of a separate reasoning_content field, which is worse for JSON
    parsing; it works cleanly on the Qwen3.x models. Prefer leaving thinking on
    for Kimi.
    """
    endpoint = MODEL_ENDPOINTS.get(model_key)
    if not endpoint:
        raise ValueError(f"Unknown model: {model_key}. Available: {list(MODEL_ENDPOINTS.keys())}")

    # Withdrawn entries are kept in the registry so archived runs that stamped
    # their model id stay interpretable, but calling one reaches the gateway as
    # an opaque 403 partway into a batch. Fail here instead, naming the reason.
    if endpoint.get("withdrawn"):
        live = [k for k, v in MODEL_ENDPOINTS.items()
                if v.get("base_url") == endpoint.get("base_url")
                and not v.get("withdrawn")]
        raise ValueError(
            f"{model_key} ({endpoint['model']}) is withdrawn: "
            f"{endpoint['withdrawn']}. It is retained only so archived runs "
            f"remain readable. Live models on the same endpoint: {live}")

    # Each endpoint declares which env var its key lives in ("api_key_env"), so
    # multiple providers (OpenAI, the SDSC gateway, SwissAI, …) can coexist
    # without one provider's key leaking into another's requests. A literal
    # "api_key" (e.g. "EMPTY" for endpoints that don't check it) wins if set.
    api_key = endpoint.get("api_key") or os.getenv(endpoint.get("api_key_env", ""))
    if not api_key:
        raise ValueError(f"API key required for {model_key}.")

    config: dict = {
        "model": endpoint["model"],
        "base_url": endpoint["base_url"],
        "api_key": api_key,
        "api_type": "openai",
        "timeout": timeout,
        "stream": True
    }
    if tool_choice:
        config["tool_choice"] = tool_choice
    if max_tokens is not None:
        config["max_tokens"] = max_tokens
    if logprobs or top_logprobs is not None:
        config["logprobs"] = True
    if top_logprobs is not None:
        config["top_logprobs"] = top_logprobs

    # Reasoning ("thinking") toggle for reasoning-capable vLLM endpoints. Only
    # applied where the endpoint understands it (flagged "reasoning") so we
    # never send chat_template_kwargs to gateways that reject unknown body
    # fields. Explicit arg wins; otherwise fall back to RCP_ENABLE_THINKING.
    if endpoint.get("reasoning"):
        think = enable_thinking if enable_thinking is not None else _env_enable_thinking()
        if think is not None:
            config["extra_body"] = {"chat_template_kwargs": {"enable_thinking": think}}

    return LLMConfig(config, temperature=temperature)


# ─────────────────────────────────────────────────────────────
# Schema / seeds / guideline loaders  (reused from vanilla)
# ─────────────────────────────────────────────────────────────

def load_schema(path: Path) -> Dict[str, List[List[str]]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open("r", encoding="utf8") as f:
            return json.load(f)
    if suffix != ".py":
        raise ValueError(f"Unsupported schema format: {path}")
    text = path.read_text(encoding="utf8")
    tree = ast.parse(text, filename=str(path), mode="exec")
    obj = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.upper() in {"SCHEMA", "SEEDS"}:
                    obj = ast.literal_eval(node.value)
                    break
        if obj is not None:
            break
    if obj is None and len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
        obj = ast.literal_eval(tree.body[0].value)
    if not isinstance(obj, dict):
        raise ValueError(f"Could not read dict from {path}.")
    return obj


load_seeds = load_schema  # same format


def load_decision_support(path: Path) -> List[Dict[str, str]]:
    """
    Parse Decision_support.csv — a table-based decision guide.
    Each row (LABEL, Question, Examples, Definition) becomes one section.
    Falls back to an empty list if the file is missing or unreadable.
    """
    try:
        if path.suffix.lower() == ".csv":
            import csv
            sections: List[Dict[str, str]] = []
            with open(path, newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    label = (row.get("LABEL") or "").strip()
                    question = (row.get("Question") or "").strip()
                    examples = (row.get("Examples") or "").strip()
                    definition = (row.get("Definition") or "").strip()
                    if not label:
                        continue
                    content_parts = []
                    if question:
                        content_parts.append(f"Question: {question}")
                    if definition:
                        content_parts.append(f"Definition: {definition}")
                    if examples:
                        content_parts.append(f"Examples: {examples}")
                    sections.append({
                        "title": label,
                        "content": "\n".join(content_parts),
                        "source": "decision_support",
                    })
            return sections
    except Exception:
        return []


def load_relation_guide(path: Path) -> List[Dict[str, str]]:
    """
    Parse the relation guide ("Relation schema.csv") — one row per relation,
    columns Relation, Definition, Example.

    The names are used only to check and canonicalise the relation labels the
    agents emit; the agents read names and definitions in the relation
    guideline .md. Falls back to an empty list if the file is missing or
    unreadable, which turns that check off.
    """
    try:
        if path.suffix.lower() != ".csv":
            logger.warning("Relation guide %s is not a .csv; ignoring.", path)
            return []
        import csv
        sections: List[Dict[str, str]] = []
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                name = canonicalize_relation_type(
                    row.get("Relation") or "", record_off_schema=False)
                if not name:
                    continue
                definition = (row.get("Definition") or "").strip()
                example = (row.get("Example") or "").strip()
                parts = []
                if definition:
                    parts.append(f"Definition: {definition}")
                if example:
                    parts.append(f"Examples: {example}")
                sections.append({
                    "title": name,
                    "content": "\n".join(parts),
                    "definition": definition,
                    "example": example,
                    "source": "relation_guide",
                })
        return sections
    except Exception as exc:
        logger.warning("Could not load relation guide %s: %s", path, exc)
        return []


# Section-boundary patterns for MoBiKo label guidance draft v2
_MOBIKO_V2_SECTION_STARTS = (
    re.compile(r"^Step \d"),
    re.compile(r"^[IVX]+\."),
    re.compile(r"^(Preliminary Comments|Step 1: identifying spans|Step 2: Labelling spans|General rules|Handling difficult|Typical difficult|Rule|Needs further"
               r"|Species and Taxonomic|Ecological Attributes|Human research activities|System-Level|Polysemic terms|Polysemic Terms"
               r"|Typical Difficult Cases|Rule for Tiebreaker|General Tiebreaker Rule)", re.IGNORECASE),
)


def load_guideline_from_md(path: Path) -> List[Dict[str, str]]:
    """
    Parse a Markdown guideline file into sections split on ATX headings (# / ##).
    Returns an empty list if the file cannot be read.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []

    sections: List[Dict[str, str]] = []
    title, content = "Introduction", []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            if content:
                sections.append({"title": title, "content": "\n".join(content),
                                 "source": "mobiko_v3"})
            title, content = heading, []
        else:
            if stripped or content:  # skip leading blank lines before first content
                content.append(stripped)
    if content:
        sections.append({"title": title, "content": "\n".join(content),
                         "source": "mobiko_v3"})
    return sections


def load_guideline_from_docx(path: Path) -> List[Dict[str, str]]:
    """
    Parse a .docx guideline into sections (fallback when no .md is available).
    Returns an empty list if python-docx is unavailable or parsing fails.
    """
    try:
        from docx import Document
        doc = Document(str(path))
        sections: List[Dict[str, str]] = []
        title, content = "Introduction", []

        def _is_section_boundary(text: str) -> bool:
            return any(pat.match(text) for pat in _MOBIKO_V2_SECTION_STARTS)

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            # Also treat bold short paragraphs as section headings
            is_heading = (
                _is_section_boundary(text)
                or para.style.name.startswith("Heading")
                or (len(text) < 80 and all(run.bold for run in para.runs if run.text.strip()))
            )
            if is_heading:
                if content:
                    sections.append({"title": title, "content": "\n".join(content),
                                     "source": "mobiko_v2"})
                title, content = text, []
            else:
                content.append(text)
        if content:
            sections.append({"title": title, "content": "\n".join(content),
                              "source": "mobiko_v2"})
        return sections
    except ImportError:
        return []



# ─────────────────────────────────────────────────────────────
# Tool functions  (registered with AG2 agents)
# ─────────────────────────────────────────────────────────────
# AG2 tools are plain functions with Annotated type hints.
# We use module-level state set by the orchestrator before running.

_SCHEMA: Dict[str, List[List[str]]] = {}
_TYPE_PAIR_TO_RELATIONS: Dict[Tuple[str, str], List[str]] = {}
# _ALL_ENTITY_TYPES is imported from label_norm and mutated in place.
_GUIDELINE_SECTIONS: List[Dict[str, str]] = []
_SEED_EXAMPLES: Dict[str, List[dict]] = {}
_PRECEDENT_STORE: Optional["PrecedentStore"] = None   # set per MultiAgentAnnotator instance
_GUIDELINE_SEARCH_BACKEND = "embedding"  # module-level default; override via arg or GUIDELINE_SEARCH_BACKEND env var
_DEFAULT_GUIDELINE_SEARCH_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_GUIDELINE_SEARCH_EMBEDDING_MODEL_NAME = _DEFAULT_GUIDELINE_SEARCH_EMBEDDING_MODEL
_GUIDELINE_SECTION_EMBEDDINGS: Optional[List[List[float]]] = None
_GUIDELINE_SECTIONS_HASH: Optional[str] = None  # hash of sections text; used to skip re-embedding
_GUIDELINE_EMBEDDING_MODEL = None
_GUIDELINE_EMBEDDING_MODEL_LOADED_NAME: Optional[str] = None
_GUIDELINE_EMBEDDING_ERROR: Optional[str] = None

# Relation guide ("Relation schema.csv"): the relation names, used only to
# check and canonicalise emitted relation labels.
_RELATION_GUIDE: List[Dict[str, str]] = []

_GUIDELINE_SEARCH_NO_MATCH_SUGGESTION = "This concept may not be covered in the guideline"
_GUIDELINE_EMBEDDING_MIN_SCORE = 0.25
# Relation definitions are a single sentence each, where the guideline sections
# are paragraphs, so cosine similarity against them runs lower for the same
# quality of match: "X is found inside Y" scores LOCATED_IN at 0.230 and
# CONTAINS at 0.223 — both right, both under the guideline threshold. Measured
# on the 41-relation guide; raise it only with new measurements.
_RELATION_EMBEDDING_MIN_SCORE = 0.15
_CONSISTENCY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "in", "into",
    "is", "of", "on", "or", "the", "to", "with",
}
_CONSISTENCY_MIN_TOKEN_OVERLAP = 0.5


# _FALLBACK_ENTITY_TYPES is imported from label_norm; it must stay identical to
# SCHEMA_BIODIV_LIST in src/resources_updated/entity_schema.py, which
# tests/test_entity_type_canonicalisation.py asserts.


# ─────────────────────────────────────────────────────────────
# Resolved coreferences (added 2026-11-13)
# ─────────────────────────────────────────────────────────────

def load_coref_map(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Sentence text -> its resolved references, from a relation-input JSON.

    The file is the relation annotation page's input format (a list of
    documents, each with "sentences" carrying "text" and a "coref" list, as
    written by scripts/add_coref_annotations.py). Keyed by sentence text
    because that is all the pipeline is given; a text that occurs twice gets
    the union of its references, de-duplicated by (offsets, antecedent).
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    docs = data if isinstance(data, list) else data.get("documents", [])
    out: Dict[str, List[Dict[str, Any]]] = {}
    for doc in docs:
        for sent in doc.get("sentences", []):
            entries = sent.get("coref") or []
            if not entries:
                continue
            bucket = out.setdefault(sent["text"].strip(), [])
            seen = {(e.get("start_char"), e.get("end_char"), e.get("antecedent")) for e in bucket}
            for e in entries:
                key = (e.get("start_char"), e.get("end_char"), e.get("antecedent"))
                if key not in seen:
                    bucket.append(e)
                    seen.add(key)
    return out


def _coref_block(entries: List[Dict[str, Any]]) -> str:
    """The resolved references for one sentence, as task-message text.

    Says whether the antecedent is in this sentence or an earlier one, because
    the pronoun rule treats the two differently (relation guideline,
    "Pronouns"). Sentence numbers are left out: the Annotator sees no numbering.
    """
    if not entries:
        return ""
    lines = ["Resolved references (coreference resolution over the whole abstract; "
             "use them to type a span and to find its relations):"]
    for e in sorted(entries, key=lambda e: (e.get("start_char") or 0)):
        off = e.get("antecedent_offset")
        where = ("in this sentence" if off == 0
                 else "in an earlier sentence" if isinstance(off, int) and off < 0
                 else "elsewhere in the abstract")
        span = ""
        if e.get("start_char") is not None and e.get("end_char") is not None:
            span = f' (characters {e["start_char"]}-{e["end_char"]})'
        lines.append(f'- "{e.get("text", "")}"{span} refers to '
                     f'"{e.get("antecedent", "")}", {where}.')
    return "\n".join(lines)


def _file_sha256(path: Optional[Path]) -> Optional[str]:
    """Content hash of an input, so a report can be tied to exact bytes.

    Handles DIRECTORIES too: load_sentences accepts a directory of .txt files,
    and the default input is one. Digests the sorted (name, bytes) pairs so the
    hash covers the whole input set and is stable across filesystem ordering.
    """
    if not path:
        return None
    try:
        import hashlib
        h = hashlib.sha256()
        p = Path(path)
        if p.is_dir():
            for f in sorted(p.glob("*.txt")):
                h.update(f.name.encode())
                h.update(f.read_bytes())
        else:
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        return h.hexdigest()
    except OSError as exc:
        logger.warning("Could not hash input %s: %s", path, exc)
        return None


CODE_VERSION_ENV = "MOBIKO_CODE_VERSION"


def resolve_code_version() -> Optional[str]:
    """Ask git for the version of this checkout, marking a dirty tree.

    Returns e.g. "a6367af" or "a6367af-dirty", or None outside a repo. Only
    TRACKED modifications count as dirty: untracked scratch files do not change
    what ran, modified sources do. A bare sha on a modified tree names code that
    was not the code executed, which is worse than admitting the gap.

    Call this at LAUNCH, on the machine holding the checkout, and export the
    result as MOBIKO_CODE_VERSION. See _git_commit.
    """
    import subprocess
    here = Path(__file__).resolve().parent
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                             capture_output=True, text=True, timeout=5)
        sha = rev.stdout.strip()
        if not sha:
            return None
        st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                            cwd=here, capture_output=True, text=True, timeout=10)
        return f"{sha}-dirty" if st.stdout.strip() else sha
    except Exception:
        return None


def _git_commit() -> Tuple[Optional[str], str]:
    """(code version, how we got it) for run_meta.

    Resolution order matters. Compute nodes receive a copy of the source WITHOUT
    a .git directory, so asking git on the node returns None exactly where
    provenance matters most — which is how one run shipped with a null commit
    while carrying an otherwise complete run_meta. The launcher stamps
    MOBIKO_CODE_VERSION on the machine that has the checkout; git is only the
    fallback for local runs.

    The source is returned alongside the value so an unknown version is VISIBLE
    in the record rather than indistinguishable from a field nobody wrote.
    """
    stamped = (os.getenv(CODE_VERSION_ENV) or "").strip()
    if stamped:
        return stamped, "launcher"
    discovered = resolve_code_version()
    if discovered:
        return discovered, "git"
    return None, "unavailable"


def _guideline_sections_hash(sections: List[Dict[str, str]]) -> str:
    import hashlib
    blob = json.dumps(sections, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(blob.encode()).hexdigest()


def _init_tool_state(schema, guideline_sections, seed_examples,
                     entity_types_list: Optional[list] = None,
                     guideline_search_backend: Optional[str] = None,
                     guideline_search_embedding_model: Optional[str] = None,
                     precedent_store: Optional["PrecedentStore"] = None,
                     relation_guide: Optional[List[Dict[str, str]]] = None):
    """Populate module-level state used by tool functions."""
    global _SCHEMA, _TYPE_PAIR_TO_RELATIONS, _ALL_ENTITY_TYPES
    global _GUIDELINE_SECTIONS, _SEED_EXAMPLES, _PRECEDENT_STORE
    global _GUIDELINE_SEARCH_BACKEND, _GUIDELINE_SEARCH_EMBEDDING_MODEL_NAME
    global _GUIDELINE_SECTION_EMBEDDINGS, _GUIDELINE_SECTIONS_HASH, _GUIDELINE_EMBEDDING_ERROR
    global _RELATION_GUIDE

    _PRECEDENT_STORE = precedent_store

    _SCHEMA = schema
    _GUIDELINE_SECTIONS = guideline_sections
    _SEED_EXAMPLES = seed_examples
    _GUIDELINE_SEARCH_BACKEND = (
        guideline_search_backend
        or os.getenv("GUIDELINE_SEARCH_BACKEND")
        or _GUIDELINE_SEARCH_BACKEND  # preserve module-level default ("embedding")
    ).strip().lower()
    if _GUIDELINE_SEARCH_BACKEND not in {"lexical", "embedding"}:
        logger.warning(
            "Unknown GUIDELINE_SEARCH_BACKEND=%r; falling back to embedding",
            _GUIDELINE_SEARCH_BACKEND,
        )
        _GUIDELINE_SEARCH_BACKEND = "embedding"
    new_embedding_model = (
        guideline_search_embedding_model
        or os.getenv("GUIDELINE_SEARCH_EMBEDDING_MODEL")
        or _DEFAULT_GUIDELINE_SEARCH_EMBEDDING_MODEL
    )
    new_sections_hash = _guideline_sections_hash(guideline_sections)
    if (
        new_embedding_model != _GUIDELINE_SEARCH_EMBEDDING_MODEL_NAME
        or new_sections_hash != _GUIDELINE_SECTIONS_HASH
    ):
        _GUIDELINE_SECTION_EMBEDDINGS = None
        _GUIDELINE_EMBEDDING_ERROR = None
        _GUIDELINE_SECTIONS_HASH = new_sections_hash
    _GUIDELINE_SEARCH_EMBEDDING_MODEL_NAME = new_embedding_model

    # Pre-load model + section embeddings now so the first guideline_search call
    # doesn't stall mid-annotation with a cold-start download/encode.
    if _GUIDELINE_SEARCH_BACKEND == "embedding":
        _ensure_guideline_section_embeddings()

    # Relation guide. _ALL_RELATION_TYPES is the closed vocabulary the emit-time
    # canonicaliser validates against, so it is rebuilt here and nowhere else.
    _RELATION_GUIDE = list(relation_guide or [])
    _ALL_RELATION_TYPES.clear()
    _ALL_RELATION_TYPES.update(sec["title"] for sec in _RELATION_GUIDE)

    _TYPE_PAIR_TO_RELATIONS.clear()
    _ALL_ENTITY_TYPES.clear()
    for rel, pairs in schema.items():
        for t1, t2 in pairs:
            _TYPE_PAIR_TO_RELATIONS.setdefault((t1, t2), []).append(rel)
            _ALL_ENTITY_TYPES.add(t1)
            _ALL_ENTITY_TYPES.add(t2)

    # Override inferred types with the authoritative list if provided
    if entity_types_list:
        _ALL_ENTITY_TYPES.clear()
        _ALL_ENTITY_TYPES.update(entity_types_list)


def schema_lookup(
    e1_type: Annotated[str, "First entity type, e.g. 'BIOTIC_ENTITY'"],
    e2_type: Annotated[str, "Second entity type, e.g. 'BIOTIC_PROPERTY'"],
) -> str:
    """Check which relations are valid between two entity types in the MoBiKo schema."""
    e1 = re.sub(r"[\s_]+", "_", e1_type.strip().upper())
    e2 = re.sub(r"[\s_]+", "_", e2_type.strip().upper())
    fwd = _TYPE_PAIR_TO_RELATIONS.get((e1, e2), [])
    rev = _TYPE_PAIR_TO_RELATIONS.get((e2, e1), [])
    return json.dumps({
        "e1_type": e1, "e2_type": e2,
        "valid_relations_forward": fwd,
        "valid_relations_reverse": rev,
        "e1_known": e1 in _ALL_ENTITY_TYPES,
        "e2_known": e2 in _ALL_ENTITY_TYPES,
    })


def guideline_search(
    query: Annotated[str, "Descriptive phrase including the span text AND its candidate entity type, e.g. 'habitat spatial property classification' or 'information concept vs anthropogenic entity'"],
) -> str:
    """Search the MoBiKo labelling guideline for relevant rules and classification steps."""
    backend = _GUIDELINE_SEARCH_BACKEND
    if backend == "embedding":
        try:
            results = _guideline_search_embedding(query)
            if results:  # non-empty list → return embedding results
                return _format_guideline_search_response(query, "embedding", results)
            # Empty results (no_match or short query) → fall through to lexical
            if results is None:
                logger.warning("Embedding search unavailable; falling back to lexical.")
        except Exception as exc:
            logger.warning("Embedding guideline_search failed; falling back to lexical: %s", exc)

    results = _guideline_search_lexical(query)
    return _format_guideline_search_response(query, "lexical", results)


def _format_guideline_search_response(
    query: str,
    backend: str,
    results: List[Dict[str, Any]],
) -> str:
    status = "matched" if results else "no_match"
    return json.dumps({
        "status": status,
        "backend": backend,
        "query": query,
        "results": results,
        "suggestion": None if results else _GUIDELINE_SEARCH_NO_MATCH_SUGGESTION,
    }, ensure_ascii=False)


def _guideline_search_lexical(query: str) -> List[Dict[str, Any]]:
    tokens = set(re.findall(r"\w+", query.lower()))
    scored = []
    for sec in _GUIDELINE_SECTIONS:
        title_tokens = set(re.findall(r"\w+", sec["title"].lower()))
        content_tokens = set(re.findall(r"\w+", sec["content"].lower()))
        score = len(tokens & title_tokens) * 3 + len(tokens & content_tokens)
        if score > 0:
            scored.append((score, sec))
    scored.sort(key=lambda x: -x[0])
    return [s[1] for s in scored[:3]]


def _guideline_search_embedding(query: str) -> Optional[List[Dict[str, Any]]]:
    section_embeddings = _ensure_guideline_section_embeddings()
    if section_embeddings is None:
        return None

    query_embedding = _embed_guideline_texts([query])[0]
    scored = []
    for sec, sec_embedding in zip(_GUIDELINE_SECTIONS, section_embeddings):
        score = _cosine_similarity(query_embedding, sec_embedding)
        if score >= _GUIDELINE_EMBEDDING_MIN_SCORE:
            scored.append((score, sec))
    scored.sort(key=lambda x: -x[0])
    return [s[1] for s in scored[:3]]


def _ensure_guideline_section_embeddings() -> Optional[List[List[float]]]:
    global _GUIDELINE_SECTION_EMBEDDINGS, _GUIDELINE_EMBEDDING_ERROR

    if _GUIDELINE_SECTION_EMBEDDINGS is not None:
        return _GUIDELINE_SECTION_EMBEDDINGS
    if not _GUIDELINE_SECTIONS:
        _GUIDELINE_SECTION_EMBEDDINGS = []
        return _GUIDELINE_SECTION_EMBEDDINGS
    if _GUIDELINE_EMBEDDING_ERROR:
        return None

    try:
        section_texts = [
            f"{sec.get('title', '')}\n{sec.get('content', '')}"
            for sec in _GUIDELINE_SECTIONS
        ]
        _GUIDELINE_SECTION_EMBEDDINGS = _embed_guideline_texts(section_texts)
        return _GUIDELINE_SECTION_EMBEDDINGS
    except Exception as exc:
        _GUIDELINE_EMBEDDING_ERROR = str(exc)
        logger.warning("Could not initialize guideline embeddings: %s", exc)
        return None


def _embed_guideline_texts(texts: List[str]) -> List[List[float]]:
    model = _get_guideline_embedding_model()
    vectors = model.encode(texts, normalize_embeddings=True)
    if hasattr(vectors, "tolist"):
        vectors = vectors.tolist()
    return [_as_float_vector(vec) for vec in vectors]


def _get_guideline_embedding_model():
    global _GUIDELINE_EMBEDDING_MODEL, _GUIDELINE_EMBEDDING_MODEL_LOADED_NAME

    if (
        _GUIDELINE_EMBEDDING_MODEL is not None
        and _GUIDELINE_EMBEDDING_MODEL_LOADED_NAME == _GUIDELINE_SEARCH_EMBEDDING_MODEL_NAME
    ):
        return _GUIDELINE_EMBEDDING_MODEL

    from sentence_transformers import SentenceTransformer

    _GUIDELINE_EMBEDDING_MODEL = SentenceTransformer(_GUIDELINE_SEARCH_EMBEDDING_MODEL_NAME)
    logger.info("Loaded embedding model: %s", _GUIDELINE_SEARCH_EMBEDDING_MODEL_NAME)
    _GUIDELINE_EMBEDDING_MODEL_LOADED_NAME = _GUIDELINE_SEARCH_EMBEDDING_MODEL_NAME
    return _GUIDELINE_EMBEDDING_MODEL


def _as_float_vector(vec: Any) -> List[float]:
    if hasattr(vec, "tolist"):
        vec = vec.tolist()
    return [float(x) for x in vec]


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _consistency_tokens(text: str) -> List[str]:
    tokens = re.findall(r"\w+", text.lower())
    return [tok for tok in tokens if tok not in _CONSISTENCY_STOPWORDS]


def _consistency_match(query_tokens: List[str], candidate_text: str) -> Optional[Tuple[float, List[str]]]:
    candidate_tokens = _consistency_tokens(candidate_text)
    if not query_tokens or not candidate_tokens:
        return None

    query_set = set(query_tokens)
    candidate_set = set(candidate_tokens)
    overlap = query_set & candidate_set
    if not overlap:
        return None

    if len(query_set) == 1:
        if len(candidate_set) == 1 and query_set == candidate_set:
            return 1.0, sorted(overlap)
        return None

    score = len(overlap) / max(len(query_set), len(candidate_set))
    if score < _CONSISTENCY_MIN_TOKEN_OVERLAP:
        return None
    return score, sorted(overlap)


def consistency_check(
    span_text: Annotated[str, "The entity text to look up, e.g. 'species'"],
) -> str:
    """Find how similar spans were labelled in existing seed examples for consistency."""
    query_tokens = _consistency_tokens(span_text)
    matches = []
    for rel, examples in _SEED_EXAMPLES.items():
        for ex in examples:
            e1 = ex.get("e1", {})
            e2 = ex.get("e2", {})
            matched = None
            e1_match = _consistency_match(query_tokens, e1.get("text", ""))
            if e1_match:
                matched = ("e1", e1, e1_match)
            else:
                e2_match = _consistency_match(query_tokens, e2.get("text", ""))
                if e2_match:
                    matched = ("e2", e2, e2_match)
            if matched:
                role, ent, (score, matched_tokens) = matched
                matches.append({
                    "relation": rel, "matched_entity": role,
                    "entity_text": ent["text"], "entity_type": ent["type"],
                    "match_score": round(score, 3),
                    "query_tokens": query_tokens,
                    "matched_tokens": matched_tokens,
                    "sentence_snippet": ex["sentence"][:120],
                })
            if len(matches) >= 5:
                return json.dumps(matches, ensure_ascii=False)
    return json.dumps(matches, ensure_ascii=False)


def list_entity_types() -> str:
    """List all valid entity types defined in the MoBiKo schema."""
    return json.dumps(sorted(_ALL_ENTITY_TYPES))


def lookup_precedent(
    span_text: Annotated[str, "Entity span to look up, e.g. 'elevation' or 'species richness'"],
) -> str:
    """
    Look up whether this entity span (or a similar one) has been annotated
    and adjudicated in an earlier sentence this session.

    Returns a list of established precedents: span text, entity type,
    rationale, and how many times it has been applied.
    If no precedent exists, returns an empty list.

    Use this BEFORE assigning a type to a span you are uncertain about,
    or to verify consistency with earlier decisions.
    """
    if _PRECEDENT_STORE is None:
        return json.dumps([])
    matches = _PRECEDENT_STORE.lookup(span_text)
    return json.dumps(
        [
            {
                "span_text": m.span_text,
                "entity_type": m.entity_type,
                "rationale": m.rationale,
                "confidence": m.confidence,
                "times_applied": m.times_applied,
                "status": m.status,
            }
            for m in matches
        ],
        ensure_ascii=False,
    )



# ─────────────────────────────────────────────────────────────
# Tool registration helper
# ─────────────────────────────────────────────────────────────

# Tools focused on proposing comprehensive annotations (entity + relation coverage)
ANNOTATOR_TOOL_FUNCTIONS = [
    (schema_lookup, "Check which relations are valid between two entity types."),
    (guideline_search, "Search the labelling guideline for relevant rules."),
    (lookup_precedent, "Look up how a span was annotated and adjudicated in earlier sentences."),
]

# Tools focused on verifying and quality-checking annotations
CRITIC_TOOL_FUNCTIONS = [
    (schema_lookup, "Check which relations are valid between two entity types."),
    (guideline_search, "Search the labelling guideline for relevant rules."),
    (lookup_precedent, "Look up how a span was adjudicated in earlier sentences this batch."),
]


def _register_tools_on_agents(
    caller: ConversableAgent,
    executor: ConversableAgent,
    tool_functions: list,
):
    """Register the given tool functions: caller proposes, executor runs."""
    for func, desc in tool_functions:
        register_function(
            func,
            caller=caller,
            executor=executor,
            name=func.__name__,
            description=desc,
        )


# ─────────────────────────────────────────────────────────────
# Tool-call extraction from AG2 chat history
# ─────────────────────────────────────────────────────────────

def _extract_tool_calls_from_msg(msg: dict) -> List[Dict[str, Any]]:
    """
    Extract structured tool-call records from a single AG2 chat-history
    message.

    AG2 represents tool calls in two message types:
      1. The *proposal* from the LLM agent:
         {"role": "assistant", "tool_calls": [{"id": ..., "function": {"name": ..., "arguments": ...}}]}
      2. The *result* from the executor:
         {"role": "tool", "tool_call_id": ..., "content": "..."}

    This function only processes type 1 (proposals).  Results are attached
    to their proposals by `_pair_tool_results` below.
    """
    raw_calls = msg.get("tool_calls") or []
    extracted: List[Dict[str, Any]] = []
    for tc in raw_calls:
        func = tc.get("function") or {}
        name = func.get("name", "")
        args_raw = func.get("arguments", "{}")
        # Try to parse arguments as JSON for cleaner logging
        try:
            args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
        except (json.JSONDecodeError, TypeError):
            args = args_raw
        extracted.append({
            "tool_call_id": tc.get("id", ""),
            "tool_name": name,
            "arguments": args,
            "result": None,   # filled in by _pair_tool_results
        })
    return extracted


def _pair_tool_results(
    chat_history: List[dict],
) -> Dict[str, str]:
    """
    Walk an AG2 chat_history and build a mapping
    tool_call_id → result_content for every tool-result message.

    AG2 ≥ 0.11 wraps all results in a ``tool_responses`` list on the outer
    role="tool" message; ``tool_call_id`` is never present at the top level.
    We iterate both formats so older and newer AG2 versions are handled.
    """
    results: Dict[str, str] = {}
    for msg in chat_history:
        if msg.get("role") != "tool":
            continue
        # AG2 ≥ 0.11: results are nested inside tool_responses
        for tr in msg.get("tool_responses", []):
            tc_id = tr.get("tool_call_id", "")
            if tc_id:
                results[tc_id] = tr.get("content", "")
        # Fallback: older format where tool_call_id is at the top level
        tc_id = msg.get("tool_call_id", "")
        if tc_id and tc_id not in results:
            results[tc_id] = msg.get("content", "")
    return results


def _collect_messages_with_tools(
    chat_history: List[dict],
    skip_first: bool = False,
) -> List[Dict[str, Any]]:
    """
    Convert an AG2 chat_history into our record format, attaching
    tool_calls (with results) to the agent message that proposed them.

    Skips pure tool-result messages (role="tool") since their content is
    folded into the proposing message's tool_calls[].result field.
    """
    # First pass: collect all tool results keyed by call ID
    result_map = _pair_tool_results(chat_history)

    messages: List[Dict[str, Any]] = []
    for i, msg in enumerate(chat_history):
        if skip_first and i == 0:
            continue
        # Skip bare tool-result messages — they'll be paired with proposals
        if msg.get("role") == "tool":
            continue

        agent = msg.get("name", msg.get("role", "unknown"))
        content = msg.get("content", "") or ""

        # Extract and enrich tool calls
        tool_calls = _extract_tool_calls_from_msg(msg)
        for tc in tool_calls:
            tc_id = tc.get("tool_call_id", "")
            if tc_id in result_map:
                tc["result"] = result_map[tc_id]

        messages.append({
            "agent": agent,
            "content": content,
            "tool_calls": tool_calls,   # empty list if no tool calls
        })

    return messages


# ─────────────────────────────────────────────────────────────
# Termination helpers
# ─────────────────────────────────────────────────────────────

def _is_final_terminate_msg(msg: dict) -> bool:
    """True only when TERMINATE is the final standalone line."""
    content = msg.get("content", "") or ""
    lines = [line.strip() for line in content.strip().splitlines() if line.strip()]
    return bool(lines and lines[-1] == "TERMINATE")


def _critic_is_satisfied(msg: dict) -> bool:
    """
    Return True when the Critic's message signals no remaining issues.

    Checks for explicit TERMINATE first, then falls back to parsing the
    Critic's JSON: if both 'disagreements' and 'missing_annotations' are
    empty lists, the conversation can stop without the LLM saying TERMINATE.
    """
    content = msg.get("content", "") or ""
    if _is_final_terminate_msg(msg):
        return True
    # Strip thinking blocks before trying to parse JSON
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            parsed = json.loads(match.group())
            no_disagreements = len(parsed.get("disagreements", ["placeholder"])) == 0
            no_missing = len(parsed.get("missing_annotations", ["placeholder"])) == 0
            if no_disagreements and no_missing:
                return True
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    return False


# A turn's prompt is not a turn's output. The revision prompts embed the agent's
# OWN previous JSON (see _build_annotator_revision_msg), so a termination check
# that asks only "does this content parse as my output?" fires the moment the
# prompt arrives — ending the turn before the model is ever called. That is what
# silently disabled round 2 of the deliberation loop on every run: rounds_used
# said 2, while the round-2 Annotator turn recorded 0 tokens and 0.0 seconds.
#
# Every prompt we construct is tagged with this sentinel and the check refuses to
# terminate on a message carrying it. A sentinel rather than a role/name test
# because both the prompt and the agent's real reply reach the executor from the
# same sender, so AG2's message metadata cannot separate them.
TASK_PROMPT_SENTINEL = "<!-- mobiko:task-prompt -->"


def tag_task_prompt(message: str) -> str:
    """Mark a message as a prompt, so no termination check mistakes it for output."""
    return f"{TASK_PROMPT_SENTINEL}\n{message}"


def _make_structured_termination_check(
    parse_fn: Callable[[str], Optional[Any]],
) -> Callable[[dict], bool]:
    """Build an ``is_termination_msg`` that also accepts a message whose
    content already parses as a complete, schema-valid structured output for
    this agent's role (via ``parse_fn``, e.g. ``_parse_annotator_output``) —
    purely "has this turn's output been produced", independent of what it
    says (unlike ``_critic_is_satisfied``, which judges the Critic's verdict).

    Not every model reliably appends the requested trailing "TERMINATE" line
    once it has produced valid JSON. Requiring that literal string strictly
    just makes ag2 bounce an empty auto-reply back and re-invoke the agent on
    unchanged input, which regenerates the same output verbatim until
    ``_agent_turn_max_turns()`` forces a stop — wasted calls that also flood
    the console with duplicate content.
    """
    def _is_done(msg: dict) -> bool:
        content = (msg.get("content") or "").strip()
        # A tagged prompt can never be this turn's output, however well it parses.
        if TASK_PROMPT_SENTINEL in content:
            return False
        if _is_final_terminate_msg(msg):
            return True
        return bool(content) and parse_fn(content) is not None
    return _is_done


# ─────────────────────────────────────────────────────────────
# Default document paths (relative to this file)
# ─────────────────────────────────────────────────────────────

_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_DECISION_SUPPORT = _THIS_DIR / "Decision_support.csv"
_DEFAULT_GUIDELINE = _THIS_DIR / "MoBiKo_label_guidance_v4.md"
# The relation names, used to check and canonicalise the relation labels the
# agents emit. Not shown to the agents: the relation guideline below lists them.
_DEFAULT_RELATION_GUIDE = _THIS_DIR / "Relation schema.csv"
# The narrative relation guideline. Unlike the CSV it IS rendered into the
# prompts of every role (see MultiAgentAnnotator.__init__).
_DEFAULT_RELATION_GUIDELINE = _THIS_DIR / "MoBiKo relation annotation guideline.md"

# Markdown escapes Google Docs exports put before _ [ ] + = * (HAS\_VALUE).
# Left in, the agents would read relation names that do not exist.
_MD_ESCAPE_RE = re.compile(r"\\([_\[\]+=*#>|-])")


def load_relation_guideline(path: Path) -> List[Dict[str, str]]:
    """The narrative relation guideline as sections, markdown escapes removed."""
    sections = load_guideline_from_md(path)
    for sec in sections:
        sec["title"] = _MD_ESCAPE_RE.sub(r"\1", sec["title"]).strip("* ")
        sec["content"] = _MD_ESCAPE_RE.sub(r"\1", sec["content"])
        sec["source"] = "relation_guideline"
    return [sec for sec in sections if sec["title"].strip() or sec["content"].strip()]


# ─────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
# Deliberation diff helpers
# ─────────────────────────────────────────────────────────────

def _diff_annotator_rounds(
    prev: AnnotatorOutput,
    curr: AnnotatorOutput,
) -> str:
    """
    Compare two successive AnnotatorOutput objects and return a concise
    natural-language summary of what changed (added / removed / re-typed
    entities and relations).

    Returns an empty string if nothing changed.
    """
    changes: List[str] = []

    # ── Entity diffs ──────────────────────────────────────────
    prev_ents = {(e.text.lower(), e.entity_type) for e in prev.entities}
    curr_ents = {(e.text.lower(), e.entity_type) for e in curr.entities}

    # Entities present in prev but not curr (removed or re-typed)
    prev_texts = {text for text, _ in prev_ents}
    curr_texts = {text for text, _ in curr_ents}

    added_texts = curr_texts - prev_texts
    removed_texts = prev_texts - curr_texts

    # Entities whose text stayed but type changed
    shared_texts = prev_texts & curr_texts
    prev_by_text = {text: typ for text, typ in prev_ents}
    curr_by_text = {text: typ for text, typ in curr_ents}
    for text in sorted(shared_texts):
        old_type = prev_by_text.get(text)
        new_type = curr_by_text.get(text)
        if old_type and new_type and old_type != new_type:
            changes.append(f'Re-typed "{text}": {old_type} → {new_type}')

    if added_texts:
        added_details = []
        for text in sorted(added_texts):
            typ = curr_by_text.get(text, "?")
            added_details.append(f'"{text}" ({typ})')
        changes.append(f"Added entities: {', '.join(added_details)}")

    if removed_texts:
        removed_details = []
        for text in sorted(removed_texts):
            typ = prev_by_text.get(text, "?")
            removed_details.append(f'"{text}" ({typ})')
        changes.append(f"Removed entities: {', '.join(removed_details)}")

    # ── Relation diffs ────────────────────────────────────────
    # The property is part of the key: adding or dropping a Negation turns a
    # relation into its opposite, and has to show up as a change.
    def _rel_key(r: RelationFlat) -> tuple:
        return (r.e1_text.lower(), r.relation, r.e2_text.lower(), r.property)

    def _fmt(k: tuple) -> str:
        e1, rel, e2, prop = k
        return f"({e1}, {rel}, {e2}{', ' + prop if prop else ''})"

    prev_rels = {_rel_key(r) for r in prev.relations}
    curr_rels = {_rel_key(r) for r in curr.relations}

    added_rels = curr_rels - prev_rels
    removed_rels = prev_rels - curr_rels

    if added_rels:
        changes.append(
            f"Added {len(added_rels)} relation(s): "
            + "; ".join(_fmt(k) for k in sorted(added_rels))
        )
    if removed_rels:
        changes.append(
            f"Removed {len(removed_rels)} relation(s): "
            + "; ".join(_fmt(k) for k in sorted(removed_rels))
        )

    return " | ".join(changes)


# ─────────────────────────────────────────────────────────────
# Precedent Store — cross-sentence annotation memory
# ─────────────────────────────────────────────────────────────

class PrecedentStore:
    """
    Stores adjudicated entity-type and relation-type decisions made in
    earlier sentences of the current batch, so the Annotator can apply
    them consistently instead of re-deliberating the same spans.

    Design principles
    -----------------
    * Only *authoritative* decisions are injected into agent context:
      those where the Critic did not dispute the label AND the Adjudicator
      had high confidence (≥ LOW_CONFIDENCE_THRESHOLD).
    * Low-confidence or critically-disputed decisions enter a *provisional*
      pool that is excluded from automatic reuse but is visible in logs.
    * The store is batch-scoped: it is reset between independent batches
      but persists across sentences within a single annotate_batch() call.
    * Error propagation is mitigated by the provisional pool and by
      tracking `times_applied` — a type that appears as an authoritative
      precedent but is consistently re-challenged by the Critic should
      be moved to provisional by the caller.
    """

    _STOP: set = {
        "a", "an", "and", "are", "as", "at", "by", "for", "from",
        "in", "into", "is", "it", "its", "of", "on", "or", "the", "to", "with",
    }

    def __init__(self) -> None:
        self.entity_entries: List[PrecedentEntry] = []
        self.relation_entries: List[RelationPrecedent] = []
        self.provisional: List[PrecedentEntry] = []

    # ── Helpers ──────────────────────────────────────────────

    @staticmethod
    def _norm(text: str) -> str:
        return " ".join(text.lower().split())

    @classmethod
    def _tokens(cls, text: str) -> List[str]:
        return [t for t in re.findall(r"\w+", text.lower()) if t not in cls._STOP]

    @classmethod
    def _overlap(cls, a: str, b: str) -> float:
        ta, tb = set(cls._tokens(a)), set(cls._tokens(b))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / max(len(ta), len(tb))

    # ── Writing ───────────────────────────────────────────────

    def add_entity(
        self,
        span_text: str,
        entity_type: str,
        rationale: str,
        confidence: float,
        source_sentence: str,
    ) -> str:
        """
        Add or update an entity precedent.
        Returns "authoritative", "provisional", or "updated" (if already existed).
        """
        norm = self._norm(span_text)

        # Update if the same span already exists
        for entry in self.entity_entries:
            if self._norm(entry.span_text) == norm:
                if entity_type == entry.entity_type:
                    entry.times_applied += 1
                    return "updated"
                else:
                    # Conflict: same span, different type — move to provisional
                    self.provisional.append(PrecedentEntry(
                        span_text=span_text,
                        entity_type=entity_type,
                        rationale=f"CONFLICT with existing {entry.entity_type}. {rationale}",
                        confidence=confidence,
                        source_sentence=source_sentence,
                        status="provisional",
                    ))
                    return "provisional"

        # New entry
        entry = PrecedentEntry(
            span_text=norm,
            entity_type=entity_type,
            rationale=rationale,
            confidence=confidence,
            source_sentence=source_sentence[:80],
            status="authoritative" if confidence >= LOW_CONFIDENCE_THRESHOLD else "provisional",
        )
        if entry.status == "authoritative":
            self.entity_entries.append(entry)
        else:
            self.provisional.append(entry)
        return entry.status

    def add_relation(
        self,
        e1_type: str,
        relation: str,
        e2_type: str,
        rationale: str,
        confidence: float,
        source_sentence: str,
    ) -> None:
        """Add a relation-type precedent (keyed on type triple, not span text)."""
        key = (e1_type.upper(), relation.upper(), e2_type.upper())
        for entry in self.relation_entries:
            if (entry.e1_type, entry.relation, entry.e2_type) == key:
                entry.times_applied += 1
                return
        self.relation_entries.append(RelationPrecedent(
            e1_type=key[0], relation=key[1], e2_type=key[2],
            rationale=rationale,
            confidence=confidence,
            source_sentence=source_sentence[:80],
        ))

    def add_from_adjudication(
        self,
        constrained: "ConstrainedAdjudication",
        source_sentence: str,
    ) -> List[str]:
        """
        Extract authoritative decisions from a ConstrainedAdjudication and
        populate the store.  Returns list of span_texts newly added as
        authoritative (excludes provisional and updated entries).
        """
        added: List[str] = []
        for ent in constrained.final_entities:
            # Always attempt to add — add_entity routes to provisional if
            # confidence is below threshold or there is a conflict.
            # Flagged items (genuinely ambiguous) are skipped.
            if ent.text in constrained.flagged_for_human_review:
                continue
            status = self.add_entity(
                span_text=ent.text,
                entity_type=ent.entity_type,
                rationale=ent.reasoning or "",
                confidence=ent.confidence if ent.confidence is not None else 1.0,
                source_sentence=source_sentence,
            )
            if status == "authoritative":
                added.append(ent.text)
        for rel in constrained.final_relations:
            if rel.confidence is None or rel.confidence >= LOW_CONFIDENCE_THRESHOLD:
                self.add_relation(
                    e1_type=rel.e1_type,
                    relation=rel.relation,
                    e2_type=rel.e2_type,
                    rationale=rel.reasoning or "",
                    confidence=rel.confidence or 1.0,
                    source_sentence=source_sentence,
                )
        return added

    # ── Reading ───────────────────────────────────────────────

    def lookup(self, span_text: str, threshold: float = 0.6) -> List[PrecedentEntry]:
        """
        Return authoritative precedents whose span_text overlaps with
        the query above `threshold`.  Sorted by overlap descending.
        """
        scored: List[Tuple[float, PrecedentEntry]] = []
        for entry in self.entity_entries:
            score = self._overlap(span_text, entry.span_text)
            if score >= threshold:
                scored.append((score, entry))
        scored.sort(key=lambda x: -x[0])
        return [e for _, e in scored[:5]]

    def to_context_block(self, max_entries: int = 20, tool: bool = True) -> str:
        """
        Produce a compact string for injection into the Annotator's
        task message.  Shows the most-applied authoritative precedents.

        Returns an empty string if the store has no entries yet. ``tool``
        says whether lookup_precedent is registered (CoNLL only).
        """
        if not self.entity_entries:
            return ""

        # Most frequently applied first, then by insertion order
        sorted_entries = sorted(
            self.entity_entries, key=lambda e: -e.times_applied
        )[:max_entries]

        lines = ["## Established Precedents (apply these consistently across sentences)",
                 "These decisions were adjudicated in earlier sentences this batch. "
                 "Apply them directly without re-deliberating"
                 + (" — use lookup_precedent if you need to verify a specific span.\n"
                    if tool else ".\n")]

        for e in sorted_entries:
            freq = f" (×{e.times_applied})" if e.times_applied > 0 else ""
            rationale = f"  ← {e.rationale}" if e.rationale else ""
            lines.append(f'- "{e.span_text}" → {e.entity_type}{freq}{rationale}')

        if self.relation_entries:
            lines.append("\nEstablished relation precedents:")
            for r in self.relation_entries[:10]:
                freq = f" (×{r.times_applied})" if r.times_applied > 0 else ""
                lines.append(f"- ({r.e1_type}, {r.relation}, {r.e2_type}){freq}")

        return "\n".join(lines)

    def stats(self) -> Dict[str, Any]:
        """Return a summary dict for logging."""
        return {
            "authoritative_entities": len(self.entity_entries),
            "provisional_entities": len(self.provisional),
            "relation_triples": len(self.relation_entries),
            "total_applications": sum(e.times_applied for e in self.entity_entries),
        }

    # ── Persistence ───────────────────────────────────────────

    def save(self, path: Path) -> None:
        """
        Atomically write the store to a JSON file.

        Uses write-to-temp-then-rename so a crash mid-write never corrupts
        the existing file.  The stored format is a plain dict so it is
        human-readable and easy to inspect or edit manually.
        """
        data = {
            "entity_entries":    [e.model_dump() for e in self.entity_entries],
            "relation_entries":  [r.model_dump() for r in self.relation_entries],
            "provisional":       [e.model_dump() for e in self.provisional],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)          # atomic on POSIX; best-effort on Windows
        logger.debug("Precedent store saved → %s  (%d authoritative, %d provisional)",
                     path, len(self.entity_entries), len(self.provisional))

    @classmethod
    def load(cls, path: Path) -> "PrecedentStore":
        """
        Load a store from a JSON file previously written by :meth:`save`.

        Returns an empty store if the file does not exist, so callers can
        always do ``store = PrecedentStore.load(path)`` unconditionally.
        """
        path = Path(path)
        store = cls()
        if not path.exists():
            logger.info("No precedent store found at %s — starting fresh.", path)
            return store
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            # Stores written before 2026-11-13 spell entity types with spaces;
            # canonicalise so they compare equal to today's underscore labels.
            def _ent(e):
                return {**e, "entity_type": canonicalize_entity_type(e.get("entity_type"))}

            def _rel(r):
                return {**r, "e1_type": canonicalize_entity_type(r.get("e1_type")),
                        "e2_type": canonicalize_entity_type(r.get("e2_type"))}
            store.entity_entries   = [PrecedentEntry(**_ent(e))    for e in data.get("entity_entries",   [])]
            store.relation_entries = [RelationPrecedent(**_rel(r)) for r in data.get("relation_entries", [])]
            store.provisional      = [PrecedentEntry(**_ent(e))    for e in data.get("provisional",      [])]
            logger.info(
                "Precedent store loaded from %s — %d authoritative, %d provisional, %d relations.",
                path, len(store.entity_entries), len(store.provisional), len(store.relation_entries),
            )
        except Exception as exc:
            logger.warning("Could not load precedent store from %s: %s — starting fresh.", path, exc)
        return store


# ─────────────────────────────────────────────────────────────
# Character offset resolution
# ─────────────────────────────────────────────────────────────

def _locate(sentence: str, text: str) -> Dict[str, Any]:
    """Offset payload for one span text: chosen position + ambiguity count.

    The chosen position is the FIRST occurrence, which is a guess whenever
    n_candidates > 1. The count is stored alongside precisely so that a
    consumer can decline to trust the guess; `_fill_char_offsets` makes the
    same first-occurrence choice for the Adjudicator's entities but has
    relation partners available to disambiguate, which per-round output does
    not.
    """
    occ = _span_occurrences(sentence, text)
    return {"start": occ[0][0] if occ else None,
            "end": occ[0][1] if occ else None,
            "n_candidates": len(occ)}


def _resolve_round_spans(sentence: str, round_idx: int,
                         annotator_out, critic_out) -> Tuple[Optional[Dict[str, Any]],
                                                             Optional[Dict[str, Any]]]:
    """Structured, offset-carrying snapshots of one round's two agent turns.

    Returns (annotator_round, critic_round); either is None if that agent
    produced nothing parseable in this round. The Critic's three acts stay
    separated — an agreement, a disagreement and a missing-span claim are
    different assertions and pooling them has previously hidden effects.
    """
    ann = None
    if annotator_out is not None:
        ann = {"round": round_idx + 1, "entities": [
            {"text": e.text, "entity_type": e.entity_type,
             "confidence": e.confidence, **_locate(sentence, e.text)}
            for e in (annotator_out.entities or [])
        ]}

    crit = None
    if critic_out is not None:
        crit = {
            "round": round_idx + 1,
            "disagreements": [
                {"target": d.target, "annotator_label": d.annotator_label,
                 "proposed_label": d.proposed_label, "severity": d.severity,
                 **_locate(sentence, d.target)}
                for d in (critic_out.disagreements or [])
            ],
            "missing_annotations": [
                {"text": m.text, "entity_type": m.entity_type,
                 **_locate(sentence, m.text)}
                for m in (critic_out.missing_annotations or [])
            ],
            "agreements": [
                {"target": a.target, "label": a.label,
                 **_locate(sentence, a.target)}
                for a in (critic_out.agreements or [])
            ],
        }
    return ann, crit


def _span_occurrences(sentence: str, text: str) -> List[Tuple[int, int]]:
    """Every character position in `sentence` where span `text` occurs.

    THE single place span text is located in a sentence. Used by
    _fill_char_offsets for the Adjudicator's entities and by
    _resolve_round_spans for the Annotator's and Critic's per-round output, so
    one definition of "where is this span" serves every consumer and the
    analysis layer never has to guess.

    Matching is case-insensitive and tolerant of any whitespace run standing in
    for another (a sentence stored with a newline where the agent saw a space
    still matches). Offsets index the ORIGINAL sentence and `end` is the true
    match end, so a span whose internal whitespace differs in width is still
    sliced correctly.

    Verified bit-identical to the previous inline implementation on all 17,149
    entities of the 17 archived runs, while additionally being correct where
    collapsing whitespace would have shifted later positions.
    """
    t = (text or "").strip()
    if not t:
        return []
    parts = [re.escape(p) for p in t.split()]
    pattern = r"\s+".join(parts) if parts else re.escape(t)
    return [(m.start(), m.end())
            for m in re.finditer(pattern, sentence, flags=re.IGNORECASE)]



# ─────────────────────── mentions with the same text ───────────────────────
#
# Inside the pipeline an entity is identified by (normalised text, k): the k-th
# mention of that text in an agent's list. A text that occurs once keeps key
# (text, 0), exactly as when entities were keyed by text alone, so output
# without ids behaves as before. Ids only say which of two same-text mentions a
# relation means; after merging, final ids are renumbered e1..en, because the
# Annotator's and the Adjudicator's id spaces are independent and can collide.

def _mention_norm(text: str) -> str:
    text = (text or "").strip().strip("\"'`")
    return re.sub(r"\s+", " ", text).lower()


def _entity_keys(entities: List["EntityAnnotation"]) -> List[Tuple[str, int]]:
    """(normalised text, k) per entity, k counting earlier mentions of that text."""
    seen: Counter = Counter()
    keys = []
    for e in entities:
        t = _mention_norm(e.text)
        keys.append((t, seen[t]))
        seen[t] += 1
    return keys


def _endpoint_key(text: str, eid: Optional[str], entities: List["EntityAnnotation"],
                  keys: List[Tuple[str, int]]) -> Tuple[str, int]:
    """The key of the mention a relation argument names: by id when it has one
    that the list knows, else the first mention of its text."""
    if eid:
        for e, k in zip(entities, keys):
            if e.id == eid:
                return k
    return (_mention_norm(text), 0)


def _renumber_ids(entities: List["EntityAnnotation"], keys: List[Tuple[str, int]],
                  relations: List["RelationFlat"],
                  rel_keys: List[Tuple[Tuple[str, int], Tuple[str, int]]]
                  ) -> Tuple[List["EntityAnnotation"], List["RelationFlat"]]:
    """Final ids e1..en in entity order; each relation pointed at its mentions.

    ``rel_keys`` gives each relation's (e1 key, e2 key), already resolved in
    the list the relation came from. An argument whose mention is not in the
    final list keeps no id and is matched by text downstream, as before.
    """
    id_of = {}
    out_entities = []
    for i, (e, k) in enumerate(zip(entities, keys), 1):
        id_of[k] = f"e{i}"
        out_entities.append(e.model_copy(update={"id": f"e{i}"}))
    out_relations = [
        r.model_copy(update={"e1_id": id_of.get(k1), "e2_id": id_of.get(k2)})
        for r, (k1, k2) in zip(relations, rel_keys)]
    return out_entities, out_relations


def _assign_ids(entities: List["EntityAnnotation"], relations: List["RelationFlat"]
                ) -> Tuple[List["EntityAnnotation"], List["RelationFlat"]]:
    """Clean ids for one agent's own output (single-pass, blind adjudication)."""
    keys = _entity_keys(entities)
    rel_keys = [(_endpoint_key(r.e1_text, r.e1_id, entities, keys),
                 _endpoint_key(r.e2_text, r.e2_id, entities, keys)) for r in relations]
    return _renumber_ids(entities, keys, relations, rel_keys)


def _fill_char_offsets(
    sentence: str,
    entities: List[EntityAnnotation],
    relations: List[RelationAnnotation],
) -> bool:
    """
    Fill start/end character offsets in-place for entities that are missing them.

    Uses a three-pass strategy:
      1. Trivial: entity text appears exactly once → assign directly.
      2. Relation-guided: for entities with multiple occurrences, use the
         position of an already-resolved relation partner to pick the nearest
         occurrence.  Iterates until stable.
      3. Fallback: any remaining unresolved entity gets its first occurrence.

    Entity texts that cannot be located in the sentence are left with
    start/end = None and a debug log message is emitted.

    Also syncs the resolved positions into e1/e2 inside each RelationAnnotation.

    Returns True if at least one offset was filled.
    """
    if not entities:
        return False

    def _norm(text: str) -> str:
        return re.sub(r"\s+", " ", (text or "").strip().lower())

    def _key(ent: EntityAnnotation) -> Tuple[str, str]:
        return (_norm(ent.text), ent.entity_type.strip().upper())

    # Step 1: collect all occurrences of each entity text in the sentence
    # Map normalised span text → list of (start, end) in the *original* sentence
    occurrence_map: Dict[str, List[Tuple[int, int]]] = {}
    for ent in entities:
        span_norm = _norm(ent.text)
        if span_norm in occurrence_map:
            continue
        occurrence_map[span_norm] = _span_occurrences(sentence, ent.text)

    changed = False

    def _assign(ent: EntityAnnotation, start: int, end: int) -> None:
        nonlocal changed
        ent.start = start
        ent.end = end
        changed = True

    # Step 2: trivially resolved (exactly one occurrence)
    for ent in entities:
        if ent.start is not None:
            continue
        occ = occurrence_map.get(_norm(ent.text), [])
        if len(occ) == 1:
            _assign(ent, occ[0][0], occ[0][1])
        elif not occ:
            logger.debug("Could not locate span %r in sentence", ent.text)

    # Step 3: relation-guided disambiguation, iterate until stable
    def _midpoint(ent: EntityAnnotation) -> Optional[float]:
        if ent.start is not None and ent.end is not None:
            return (ent.start + ent.end) / 2.0
        return None

    for _ in range(len(entities)):  # at most len(entities) passes
        progress = False
        for ent in entities:
            if ent.start is not None:
                continue
            occ = occurrence_map.get(_norm(ent.text), [])
            if len(occ) <= 1:
                continue

            # Find relations that reference this entity
            best_start: Optional[int] = None
            best_end: Optional[int] = None
            best_dist = float("inf")
            ent_key = _key(ent)

            for rel in relations:
                partner: Optional[EntityAnnotation] = None
                if _key(rel.e1) == ent_key:
                    partner = rel.e2
                elif _key(rel.e2) == ent_key:
                    partner = rel.e1

                if partner is None:
                    continue
                partner_mid = _midpoint(partner)
                if partner_mid is None:
                    continue

                # Find the occurrence closest to the resolved partner
                for (s, e) in occ:
                    dist = abs((s + e) / 2.0 - partner_mid)
                    if dist < best_dist:
                        best_dist = dist
                        best_start, best_end = s, e

            if best_start is not None:
                _assign(ent, best_start, best_end)
                progress = True

        if not progress:
            break

    # Step 4: fallback for anything still unresolved — the first occurrence no
    # other mention of the same text holds, so two "elevation" mentions in a
    # sentence that says "elevation" twice get the two positions, not one. When
    # there are more mentions than occurrences (an implied mention beside an
    # explicit one), the rest stay without offsets.
    for ent in entities:
        if ent.start is not None:
            continue
        occ = occurrence_map.get(_norm(ent.text), [])
        taken = {(o.start, o.end) for o in entities
                 if o is not ent and o.start is not None and _norm(o.text) == _norm(ent.text)}
        free = [se for se in occ if se not in taken]
        if free:
            _assign(ent, free[0][0], free[0][1])

    # Step 5: sync offsets into relation e1/e2
    # Build a lookup: (norm_text, norm_type) → lowest-start EntityAnnotation
    resolved: Dict[Tuple[str, str], EntityAnnotation] = {}
    for ent in entities:
        if ent.start is None:
            continue
        k = _key(ent)
        if k not in resolved or ent.start < resolved[k].start:
            resolved[k] = ent

    by_id = {ent.id: ent for ent in entities if ent.id}
    for rel in relations:
        for slot in (rel.e1, rel.e2):
            if slot.start is not None:
                continue
            # By id when the argument names a known mention: with two same-text
            # mentions the text alone would give every relation the earlier
            # one's position, and an implied mention must stay without one
            # rather than borrow it.
            if slot.id and slot.id in by_id:
                anchor = by_id[slot.id]
                if anchor.start is None:
                    continue
            else:
                anchor = resolved.get(_key(slot))
            if anchor is not None:
                slot.start = anchor.start
                slot.end = anchor.end
                changed = True

    return changed


class MultiAgentAnnotator:
    """
    AG2-based multi-agent annotation system.

    Parameters
    ----------
    annotator_model, critic_model : str
        Keys into MODEL_ENDPOINTS.  High-volume agents — a fast, cheaper
        model (e.g. "qwen3-35B-vllm") is appropriate here.
    adjudicator_model : str
        Key into MODEL_ENDPOINTS.  This agent does the hardest reasoning
        (cross-transcript adjudication + tiebreakers), so a stronger model
        like "gpt4o" is recommended.  Defaults to ``_DEFAULT_ADJUDICATOR_MODEL``
        which can be overridden with the ``ADJUDICATOR_MODEL`` env var.
    schema_path : Path
        Relation schema file.
    decision_support_path : Path
        Decision support .docx (table-based decision guide for the Annotator).
        Defaults to the copy in src/multi_agent_annotation/.
    guideline_path : Path
        MoBiKo labelling guideline (narrative, for Critic & Adjudicator).
        Accepts .md (preferred) or .docx (fallback).
        Defaults to the copy in src/multi_agent_annotation/.
    seeds_path : Path
        Seed examples (used by the Annotator for initial annotation context).
    max_rounds : int
        Max Annotator↔Critic turns before adjudication.
    guideline_search_backend : str
        "lexical" by default; set to "embedding" to opt into SentenceTransformer retrieval.
    """

    def __init__(
        self,
        annotator_model: str = "qwen3-32B-vllm",
        critic_model: str = "qwen3-32B-vllm",
        adjudicator_model: str = _DEFAULT_ADJUDICATOR_MODEL,
        schema_path: Optional[Path] = None,
        decision_support_path: Optional[Path] = None,
        guideline_path: Optional[Path] = None,
        relation_guide_path: Optional[Path] = None,
        use_relation_guide: bool = True,
        # The narrative relation guideline, pasted into every role's prompt.
        # Default ON (MoBiKo prompt set, not cold-start); False reproduces the
        # runs from before 12 Nov 2026, which had no such document.
        relation_guideline_path: Optional[Path] = None,
        use_guideline: bool = True,
        use_decision_support: bool = True,
        prompt_set: str = "mobiko",
        single_pass: bool = False,
        annotator_prompt: str = "auto",
        seeds_path: Optional[Path] = None,
        max_rounds: int = 3,
        entity_schema_str: Optional[str] = None,
        entity_types_list: Optional[list] = None,
        guideline_search_backend: Optional[str] = None,
        guideline_search_embedding_model: Optional[str] = None,
        precedent_store_path: Optional[Path] = None,
        use_precedent_memory: bool = False,
        request_timeout: int = 600,
        strict_critic: bool = False,
        guideline_search_mandatory: bool = True,
        # CoNLL only. MoBiKo's relation vocabulary reaches the agents through
        # the relation guideline, never as a pasted schema — its prompt module
        # has no parameter for it. CoNLL annotates no relations by
        # default, but can be handed one explicitly via --schema, and its prompts
        # still render it, so the flag stays meaningful there.
        include_relation_schema: bool = False,
        tool_choice: Optional[str] = None,
        annotator_temperature: Optional[float] = None,
        critic_temperature: Optional[float] = None,
        adjudicator_temperature: Optional[float] = None,
        annotator_max_tokens: Optional[int] = None,
        critic_max_tokens: Optional[int] = None,
        adjudicator_max_tokens: Optional[int] = None,
        cold_start: bool = False,
        use_dependency_relation_hints: bool = False,
        dependency_model: str = "en_core_web_trf",
        dependency_max_dep_distance: int = 4,
        dependency_max_candidates: int = 12,
        input_path: Optional[Path] = None,
        deliberation_mode: str = "review",
        guideline_search_enabled: bool = True,
        context_radius: int = 1,
        nested_spans: bool = False,
        # Resolved coreferences (relation-input JSON with a per-sentence
        # "coref" list); each sentence's references are added to the task
        # message. None = no references given.
        coref_path: Optional[Path] = None,
    ):
        # deliberation_mode selects the whole pipeline shape.
        #
        #   review      Annotator -> Critic reviews its output -> Adjudicator.
        #               The design every archived run used. Preserved unchanged
        #               and still runnable, because those runs are on withdrawn
        #               models and re-running this design on current ones is the
        #               only way to compare the two designs on equal footing.
        #
        #   blind_pair  Two Annotators and a Critic annotate INDEPENDENTLY, then
        #               the Critic sees the other two (anonymised, shuffled) and
        #               revises; a majority vote and an Adjudicator both decide
        #               the contested spans. Built because the review design's
        #               Critic is anchored by construction — it never commits
        #               before exposure, challenges spans the Annotator was
        #               already unsure about (rho -0.09 to -0.28, 17/17 runs),
        #               and adds +0.004 AUC over the Annotator's own confidence.
        if deliberation_mode not in ("review", "blind_pair"):
            raise ValueError(
                f"deliberation_mode must be review|blind_pair, "
                f"got {deliberation_mode!r}")
        self.deliberation_mode = deliberation_mode
        self.guideline_search_enabled = guideline_search_enabled
        self.context_radius = context_radius
        self.coref_path = Path(coref_path) if coref_path else None
        self.coref_map: Dict[str, List[Dict[str, Any]]] = (
            load_coref_map(self.coref_path) if self.coref_path else {})
        # Whether the blind-pair vote treats a span containing another as the
        # SAME mention. IoU alone penalises nesting: 'America' (10,17) inside
        # 'Corporate America' (0,17) scores 0.41 and does not merge at the usual
        # threshold, so one mention annotated at two granularities is recorded as
        # two mentions each missing from some annotators — a detection
        # disagreement where the real dispute is extent and type.
        #
        # Set from the CORPUS, not per run (corpora.CORPORA): right for CoNLL,
        # where not one of 3,288 within-annotator span pairs nests, so nesting
        # across annotators can only be an extent disagreement; wrong for MoBiKo,
        # whose annotators nest deliberately (74 pairs) because the schema
        # annotates properties inside entities.
        self.nested_spans = nested_spans
        self.max_rounds = max_rounds
        self._input_path = Path(input_path) if input_path else None
        self.use_precedent_memory = use_precedent_memory
        self.precedent_store_path = Path(precedent_store_path) if precedent_store_path else None

        # ── Dependency-parser relation-candidate net (Option A, optional) ──
        # Surfaces syntactically-connected entity pairs that have no relation to
        # the Critic as candidates to check — a recall aid, off by default.
        # Toggle via the constructor arg or DEPENDENCY_RELATION_HINTS={1,true,on}.
        _env_flag = os.getenv("DEPENDENCY_RELATION_HINTS")
        if _env_flag is not None:
            use_dependency_relation_hints = _env_flag.strip().lower() in {"1", "true", "yes", "on"}
        self.use_dependency_relation_hints = use_dependency_relation_hints
        self.relation_hinter = None
        if use_dependency_relation_hints:
            if DependencyRelationHinter is None:
                logger.warning(
                    "Dependency relation hints requested but dependency_relations "
                    "module could not be imported; disabling."
                )
                self.use_dependency_relation_hints = False
            else:
                hinter = DependencyRelationHinter(
                    model=dependency_model,
                    max_dep_distance=dependency_max_dep_distance,
                    max_candidates=dependency_max_candidates,
                )
                if hinter.available:
                    self.relation_hinter = hinter
                    logger.info(
                        "Dependency relation hints: ENABLED (model=%s, "
                        "max_dep_distance=%d, max_candidates=%d)",
                        hinter.loaded_model, dependency_max_dep_distance,
                        dependency_max_candidates,
                    )
                else:
                    logger.warning(
                        "Dependency relation hints requested but parser unavailable "
                        "(%s); disabling.", hinter.load_error,
                    )
                    self.use_dependency_relation_hints = False
        else:
            logger.info("Dependency relation hints: disabled.")

        # ── Load resources ───────────────────────────────────
        relation_schema = load_schema(schema_path) if schema_path else {}
        seeds = load_seeds(seeds_path) if seeds_path else {}

        # Decision support doc → Annotator system prompt (compact decision table)
        #
        # use_decision_support / use_guideline exist because `None` CANNOT mean
        # "no guideline" here: the `or _DEFAULT_*` fallback below turns None into
        # the MoBiKo biodiversity documents. On another corpus that silently
        # injects the wrong domain's guidance and nothing errors — the run just
        # quietly stops being the experiment you meant to run. An explicit flag is
        # the only safe way to express absence.
        if use_decision_support:
            ds_path = decision_support_path or _DEFAULT_DECISION_SUPPORT
            decision_support_sections = (
                load_decision_support(ds_path)
                if ds_path and ds_path.exists()
                else []
            )
        else:
            decision_support_sections = []
            logger.info("Decision support disabled.")

        # Narrative guideline → Critic & Adjudicator system prompts (edge cases, tiebreaker)
        # Prefers .md; falls back to .docx if the resolved path has a .docx suffix.
        gl_path = None
        if use_guideline:
            gl_path = guideline_path or _DEFAULT_GUIDELINE
            if gl_path and gl_path.exists():
                if gl_path.suffix.lower() == ".docx":
                    guidance_sections = load_guideline_from_docx(gl_path)
                else:
                    guidance_sections = load_guideline_from_md(gl_path)
            else:
                guidance_sections = []
        else:
            guidance_sections = []
            logger.info("Guideline disabled.")

        # guideline_search tool searches across both documents combined
        all_sections = decision_support_sections + guidance_sections

        # The relation guide is loaded but NOT merged into all_sections: it is a
        # separate vocabulary with its own tools, and mixing it into
        # guideline_search would put relation definitions in the way of entity
        # type queries.
        if use_relation_guide:
            rg_path = relation_guide_path or _DEFAULT_RELATION_GUIDE
            relation_guide = load_relation_guide(rg_path) if rg_path and rg_path.exists() else []
            if rg_path and not rg_path.exists():
                logger.warning("Relation guide not found at %s — relation tools "
                               "will not be registered.", rg_path)
        else:
            relation_guide = []
            logger.info("Relation guide disabled.")
        self.relation_guide_path = (relation_guide_path or _DEFAULT_RELATION_GUIDE) \
            if use_relation_guide else None

        # Relation guideline → appended to the in-prompt guideline of EVERY role
        # below, cold-start included: it is the only source of relation names.
        # Always on for MoBiKo (a missing file is an error); not on CoNLL.
        relation_guideline_sections: List[Dict[str, str]] = []
        self.relation_guideline_path = None
        if prompt_set != "conll":
            rgl_path = Path(relation_guideline_path or _DEFAULT_RELATION_GUIDELINE)
            if not rgl_path.exists():
                raise FileNotFoundError(f"Relation guideline not found: {rgl_path}")
            relation_guideline_sections = load_relation_guideline(rgl_path)
            self.relation_guideline_path = rgl_path

        # ── Precedent store (persistent memory across batches) ──
        if use_precedent_memory:
            self.precedent_store: Optional[PrecedentStore] = (
                PrecedentStore.load(self.precedent_store_path)
                if self.precedent_store_path
                else PrecedentStore()
            )
        else:
            self.precedent_store = None
            logger.info("Precedent memory disabled.")

        # No guideline_search on MoBiKo, so nothing to index (and no
        # embedding model to load).
        _init_tool_state(relation_schema,
                         all_sections if prompt_set == "conll" else [], seeds,
                         entity_types_list=entity_types_list or _FALLBACK_ENTITY_TYPES,
                         guideline_search_backend=guideline_search_backend,
                         guideline_search_embedding_model=guideline_search_embedding_model,
                         precedent_store=self.precedent_store,
                         relation_guide=relation_guide)

        logger.info(
            f"Loaded decision support: {len(decision_support_sections)} sections | "
            f"guidance: {len(guidance_sections)} sections | "
            f"relation guide: {len(relation_guide)} relations"
        )

        # MoBiKo: every role, in both modes, gets the decision table AND the
        # narrative entity guideline in full, and there is no guideline_search
        # tool (removed 2026-11-13). The corpus is small enough to paste, and a
        # search tool that some models called hundreds of times per run and
        # others never left the information each model had uncontrolled.
        #
        # CoNLL keeps its old set-up: in review mode the Annotator gets the
        # decision table, the Critic/Adjudicator the narrative guideline, and
        # guideline_search indexes both; blind-pair pastes both.
        _gs_on = prompt_set == "conll" and guideline_search_enabled
        if prompt_set != "conll":
            # Each document under its own heading, so an agent can tell the
            # decision table, the entity guideline and the relation guideline
            # apart (the prompts carry no heading of their own over them).
            _entity_heading = ("## ENTITY ANNOTATION GUIDELINE (cold-start scaffold)"
                               if cold_start else "## ENTITY ANNOTATION GUIDELINE")
            _blocks = [(heading, secs) for heading, secs in (
                ("## ENTITY DECISION TABLE", decision_support_sections),
                (_entity_heading, guidance_sections),
                ("## RELATION ANNOTATION GUIDELINE", relation_guideline_sections),
            ) if secs]
            annotator_guideline = critic_guideline = "\n\n".join(
                f"{heading}\n\n{_build_guideline_summary(secs)}" for heading, secs in _blocks)
        elif deliberation_mode == "blind_pair":
            _both = _build_guideline_summary(
                decision_support_sections + guidance_sections)
            annotator_guideline = critic_guideline = _both
        else:
            annotator_guideline = _build_guideline_summary(decision_support_sections)
            critic_guideline = _build_guideline_summary(guidance_sections)

        # Build entity schema string for system prompts
        if entity_schema_str is None:
            entity_schema_str = "\n".join(
                f"- {t}" for t in (entity_types_list or _FALLBACK_ENTITY_TYPES)
            )

        # ── Build LLM configs ────────────────────────────────
        # Per-role temperatures: an explicit arg (e.g. from the reconstruction
        # loop CLI) overrides the tuned per-role default; None keeps the default.
        # The critic's default depends on strict mode.
        annotator_temp = 0.7 if annotator_temperature is None else annotator_temperature
        critic_temp = (0.5 if strict_critic else 0.3) if critic_temperature is None else critic_temperature
        adjudicator_temp = 0.1 if adjudicator_temperature is None else adjudicator_temperature

        # MoBiKo agents have no tools (guideline_search, schema_lookup and
        # lookup_precedent were removed 2026-11-13), and vLLM rejects a request
        # that sets tool_choice without tools (400 "When using `tool_choice`,
        # `tools` must be set"). demo_ag2 defaults to --tool-choice auto, so
        # drop it here; run_meta then records the effective None.
        if prompt_set != "conll" and tool_choice:
            logger.info("tool_choice=%r ignored: MoBiKo agents have no tools.", tool_choice)
            tool_choice = None

        # Per-role max completion tokens: None leaves the server default in place.
        # Bump these for reasoning models (e.g. Kimi) whose chain-of-thought eats
        # the default budget before the final answer is emitted.
        annotator_llm =build_llm_config(annotator_model, temperature=annotator_temp, timeout=request_timeout, tool_choice=tool_choice, logprobs=True, top_logprobs=ANNOTATOR_TOP_LOGPROBS, max_tokens=annotator_max_tokens)
        critic_llm = build_llm_config(critic_model, temperature=critic_temp, timeout=request_timeout, tool_choice=tool_choice, logprobs=True, top_logprobs=CRITIC_TOP_LOGPROBS, max_tokens=critic_max_tokens)
        adjudicator_llm = build_llm_config(adjudicator_model, temperature=adjudicator_temp, timeout=request_timeout, tool_choice=tool_choice, logprobs=True, top_logprobs=ADJUDICATOR_TOP_LOGPROBS, max_tokens=adjudicator_max_tokens)
        critic_mode_label = "strict" if strict_critic else "default"
        _mt = lambda v: f", max_tokens={v}" if v is not None else ""
        logger.info(
            f"Models — annotator: {annotator_model} (t={annotator_temp}{_mt(annotator_max_tokens)}) | "
            f"critic: {critic_model} (mode={critic_mode_label}, t={critic_temp}{_mt(critic_max_tokens)}) | "
            f"adjudicator: {adjudicator_model} (t={adjudicator_temp}{_mt(adjudicator_max_tokens)})"
        )
        logger.info(
            "guideline_search: %s",
            ("mandatory" if guideline_search_mandatory else "optional") if _gs_on
            else "off (guidelines pasted in full)",
        )
        logger.info(
            "tool_choice: %s",
            tool_choice if tool_choice else "auto (server default)",
        )

        # Per-role termination checks: literal "TERMINATE", OR the message
        # already parses as that role's complete structured output — see
        # _make_structured_termination_check. Shared between each agent and
        # its executor since either side may be the one ag2 evaluates first.
        annotator_is_done = _make_structured_termination_check(
            MultiAgentAnnotator._parse_annotator_output)
        critic_is_done = _make_structured_termination_check(
            MultiAgentAnnotator._parse_critic_output)
        adjudicator_is_done = _make_structured_termination_check(
            MultiAgentAnnotator._parse_adjudicator_output)

        # ── Select prompt set ────────────────────────────────
        # Cold-start (RQ-D reconstruction loop): the guideline is a definitions-only
        # scaffold, so swap in prompts that ground decisions in domain expertise +
        # explicit reasoning rather than verbatim guideline citation — which against
        # an empty guideline would force fabrication or make the Critic rubber-stamp,
        # starving the loop of the disagreement signal it mines. Cold-start takes
        # precedence over strict_critic for the Critic's prompt.
        # Single-pass mode: the Annotator runs once and its output IS the final
        # annotation. Needed as the control arm for "does deliberation help" --
        # scoring the pipeline's own Annotator instead measures a component told to
        # over-produce for a downstream Critic, which is not a single-pass system.
        self.single_pass = single_pass
        # Which annotator prompt to render, stated rather than inferred.
        #   auto     -> solo when single_pass, pipeline otherwise (the sane default)
        #   pipeline -> the coverage-first prompt ("over-annotate, the Critic will
        #               filter"). Correct as stage one of a pipeline.
        #   solo     -> written for a system running alone; output is final.
        # Combining single_pass with the pipeline prompt is ALLOWED but warned
        # about: it reproduces the flawed measurement of scoring a component that
        # was told to over-produce, which is not a single-pass system.
        if annotator_prompt not in ("auto", "pipeline", "solo"):
            raise ValueError(
                f"annotator_prompt must be auto|pipeline|solo, got {annotator_prompt!r}")
        _use_solo = (annotator_prompt == "solo"
                     or (annotator_prompt == "auto" and single_pass))
        if _use_solo and cold_start:
            raise ValueError(
                "annotator_prompt=solo is incompatible with cold_start: there is no "
                "cold-start variant of the solo prompt. Write one before combining them.")
        if single_pass and not _use_solo:
            logger.warning(
                "single_pass with the PIPELINE annotator prompt: the annotator is being "
                "told to over-annotate because a Critic will filter, but no Critic will "
                "run. This is not a valid single-pass control arm.")
        if _use_solo and not single_pass:
            logger.warning(
                "solo annotator prompt with the FULL pipeline: the Critic and Adjudicator "
                "will review output produced without the coverage-first instruction.")
        try:
            _P = PROMPT_MODULES[prompt_set]
        except KeyError:
            raise ValueError(
                f"unknown prompt_set {prompt_set!r}; expected one of "
                f"{sorted(PROMPT_MODULES)}") from None
        if cold_start:
            _annotator_prompt_fn = _P._annotator_system_msg_coldstart
            _critic_prompt_fn = _P._critic_system_msg_coldstart
            _adjudicator_prompt_fn = _P._adjudicator_system_msg_coldstart
            logger.info("prompt set: %s COLD-START (expertise-grounded; guideline treated as scaffold)",
                        prompt_set)
        else:
            _annotator_prompt_fn = (_P._annotator_system_msg_solo if _use_solo
                                    else _P._annotator_system_msg)
            _critic_prompt_fn = (_P._critic_system_msg_strict if strict_critic
                                 else _P._critic_system_msg)
            _adjudicator_prompt_fn = _P._adjudicator_system_msg
            logger.info("prompt set: %s%s%s", prompt_set,
                        " (strict critic)" if strict_critic else "",
                        " [SINGLE-PASS: annotator only]" if single_pass else "")

        if deliberation_mode == "blind_pair":
            # All three annotating agents share ONE prompt — the standalone
            # annotator prompt, with no over-generation mandate and no promise
            # that a reviewer will correct them. The Critic is a third
            # independent annotator here, not a reviewer, so it gets the
            # annotator prompt too and _critic_system_msg is not used at all.
            # Its two stages are driven by task messages.
            _annotator_prompt_fn = _P._annotator_system_msg_solo
            _critic_prompt_fn = _P._annotator_system_msg_solo
            _adjudicator_prompt_fn = _P._adjudicator_system_msg_blind
            logger.info("prompt set: blind_pair (standalone annotator prompt "
                        "for Annotator A, Annotator B and Critic)")

        # The two prompt sets take different relation arguments because the two
        # corpora treat relations differently. Selecting the kwargs by prompt set
        # keeps each module's signature honest, rather than forcing a union of
        # both onto both and having one silently ignore half of it.
        if prompt_set == "conll":
            _rel_prompt_kwargs = {"include_relation_schema": include_relation_schema}
        else:
            # MoBiKo: relation properties, split counts, mention ids, the verb
            # rule and pronoun anchors are always in the prompts (13 Nov 2026).
            _rel_prompt_kwargs = {}

        # guideline_search settings go only to the CoNLL prompts, and only to
        # the functions that declare them (see _accepted below).
        _gs_kwargs = ({"guideline_search_enabled": guideline_search_enabled,
                       "guideline_search_mandatory": guideline_search_mandatory}
                      if prompt_set == "conll" else {})

        # In blind_pair mode the Critic is a third independent ANNOTATOR, so it
        # takes the annotator prompt — which has no `precedent_memory` parameter
        # and would raise on the critic's kwargs. Its termination check must also
        # parse ANNOTATOR output, or the turn never ends: the agent emits
        # {entities, relations, ...} and a check looking for {disagreements, ...}
        # would not recognise it as finished.
        # Not every prompt function declares the guideline_search settings;
        # passing one it does not declare raises TypeError, so each function
        # gets only the ones it declares.
        def _accepted(fn, kw):
            params = inspect.signature(fn).parameters
            return {k: v for k, v in kw.items() if k in params}

        if deliberation_mode == "blind_pair":
            _critic_prompt_kwargs = dict(_rel_prompt_kwargs,
                                         **_accepted(_critic_prompt_fn, _gs_kwargs))
            critic_is_done = annotator_is_done
        else:
            # Only the CoNLL Critic prompts take precedent_memory: MoBiKo has no
            # lookup_precedent tool (removed 2026-11-13).
            _critic_prompt_kwargs = dict(_rel_prompt_kwargs,
                                         **_accepted(_critic_prompt_fn, _gs_kwargs),
                                         **_accepted(_critic_prompt_fn, {
                                             "precedent_memory": use_precedent_memory}))

        # ── Create agents ────────────────────────────────────
        self.annotator = ConversableAgent(
            name="Annotator",
            system_message=_annotator_prompt_fn(
                annotator_guideline, entity_schema_str, relation_schema,
                **_rel_prompt_kwargs, **_accepted(_annotator_prompt_fn, _gs_kwargs)),
            llm_config=annotator_llm,
            human_input_mode="NEVER",
            is_termination_msg=annotator_is_done,
        )

        self.critic = ConversableAgent(
            name="Critic",
            system_message=_critic_prompt_fn(
                critic_guideline, entity_schema_str, relation_schema,
                **_critic_prompt_kwargs),
            llm_config=critic_llm,
            human_input_mode="NEVER",
            is_termination_msg=critic_is_done,
        )

        self.adjudicator = ConversableAgent(
            name="Adjudicator",
            system_message=_adjudicator_prompt_fn(
                critic_guideline, entity_schema_str, relation_schema,
                **_rel_prompt_kwargs, **_accepted(_adjudicator_prompt_fn, _gs_kwargs)),
            llm_config=adjudicator_llm,
            human_input_mode="NEVER",
            is_termination_msg=adjudicator_is_done,
        )

        # A tool executor proxy (no LLM, just runs tool calls)
        # Each agent gets its own executor so tool registrations never share
        # state across agents — shared executors caused AG2 to corrupt its
        # function_map when the same function name was registered for multiple
        # callers, producing content=None messages and a ValueError on send.
        def _make_executor(name: str, is_done: Callable[[dict], bool]) -> ConversableAgent:
            return ConversableAgent(
                name=name,
                llm_config=False,
                human_input_mode="NEVER",
                is_termination_msg=is_done,
            )

        self.annotator_executor  = _make_executor("AnnotatorExecutor", annotator_is_done)
        self.critic_executor     = _make_executor("CriticExecutor", critic_is_done)
        self.adj_executor        = _make_executor("AdjudicatorExecutor", adjudicator_is_done)

        # ── Register tools ───────────────────────────────────
        # lookup_precedent: CoNLL only, and only with precedent memory on.
        # MoBiKo dropped it 2026-11-13; with --precedent-memory a MoBiKo run
        # still shows the Annotator the established precedents in its task
        # message (PrecedentStore.to_context_block).
        if use_precedent_memory and prompt_set == "conll":
            annotator_tools = ANNOTATOR_TOOL_FUNCTIONS
            critic_tools = CRITIC_TOOL_FUNCTIONS
        else:
            annotator_tools = [t for t in ANNOTATOR_TOOL_FUNCTIONS if t[0] is not lookup_precedent]
            critic_tools = [t for t in CRITIC_TOOL_FUNCTIONS if t[0] is not lookup_precedent]
        # No sections to search means guideline_search can only ever return
        # nothing. Offering it anyway spends tokens on a tool call that cannot
        # help and invites the model to treat the empty result as evidence.
        # Not registered when the guidelines are pasted in full (MoBiKo, or
        # CoNLL with --guideline-search off): a tool the prompt never mentions
        # should not be in the tool list either.
        if not all_sections or not _gs_on:
            annotator_tools = [t for t in annotator_tools if t[0] is not guideline_search]
            critic_tools = [t for t in critic_tools if t[0] is not guideline_search]
            logger.info("guideline_search not registered.")
        # schema_lookup serves the old entity-type-pair table, which is not the
        # relation vocabulary and conflicts with the relation guideline's
        # validity rules. Dropped for MoBiKo 2026-11-13; CoNLL keeps it.
        if prompt_set != "conll":
            annotator_tools = [t for t in annotator_tools if t[0] is not schema_lookup]
            critic_tools = [t for t in critic_tools if t[0] is not schema_lookup]
        self._precedent_tool = any(t[0] is lookup_precedent for t in annotator_tools)
        _register_tools_on_agents(self.annotator,  self.annotator_executor, annotator_tools)
        _register_tools_on_agents(self.critic,     self.critic_executor,    critic_tools)
        _register_tools_on_agents(self.adjudicator, self.adj_executor,      critic_tools)

        # Built LAST so it captures EFFECTIVE config, not requested config.
        self.run_meta = self._build_run_meta(
            annotator_model=annotator_model,
            critic_model=critic_model,
            adjudicator_model=adjudicator_model,
            requested_hints=use_dependency_relation_hints,
            tool_choice=tool_choice,
            annotator_temperature=annotator_temp,
            critic_temperature=critic_temp,
            adjudicator_temperature=adjudicator_temp,
            max_rounds=max_rounds,
            deliberation_mode=deliberation_mode,
            guideline_search_enabled=_gs_on,
            context_radius=context_radius,
            nested_spans=nested_spans,
            strict_critic=strict_critic,
            cold_start=cold_start,
            use_precedent_memory=use_precedent_memory,
            dependency_model=dependency_model,
            n_guideline_sections=len(guidance_sections),
            n_decision_support_sections=len(decision_support_sections),
            # Hashed here, from the sections the prompts are built from, not
            # read back from _GUIDELINE_SECTIONS_HASH: that global is the
            # guideline_search index's hash, and MoBiKo has no index (it is
            # initialised with []), so every MoBiKo record from 2026-11-13 to
            # 2026-11-16 carries md5("[]") = d7517139... instead of the guideline.
            guideline_sections_hash=_guideline_sections_hash(all_sections),
            effective_guideline_path=str(gl_path) if gl_path else None,
            guideline_search_registered=any(
                t[0] is guideline_search for t in annotator_tools),
            include_relation_schema=include_relation_schema and prompt_set == "conll",
            relation_guide_path=str(self.relation_guide_path) if self.relation_guide_path else None,
            relation_guide_size=len(relation_guide),
            relation_guideline_path=(str(self.relation_guideline_path)
                                     if self.relation_guideline_path else None),
            relation_guideline_hash=(_guideline_sections_hash(relation_guideline_sections)
                                     if relation_guideline_sections else None),
            entity_types=list(entity_types_list) if entity_types_list else None,
            prompt_set=prompt_set,
            single_pass=single_pass,
            # Which annotator prompt actually rendered, by name and by hash of the
            # exact system message the agent received. run_meta is built after the
            # agents exist, so this is the text that ran -- not the flag that was
            # requested. "single_pass=true" with the coverage-first prompt would be
            # a silently invalid control arm, and only the hash catches that.
            annotator_prompt=("solo" if _use_solo else "pipeline"),
            annotator_prompt_requested=annotator_prompt,
            annotator_prompt_fn=_annotator_prompt_fn.__name__,
            annotator_prompt_sha=hashlib.sha256(
                self.annotator.system_message.encode("utf-8")).hexdigest()[:16],
        )

    def _build_run_meta(self, **cfg) -> Dict[str, Any]:
        _code_version, _code_version_source = _git_commit()
        """Provenance stamped onto every record this instance produces.

        Two fields deserve explanation:

        hints_effective vs hints_requested — use_dependency_relation_hints can be
        overridden by the DEPENDENCY_RELATION_HINTS env var, and is force-disabled
        if spaCy or the dependency_relations module is unavailable. The EFFECTIVE
        value is the experimental arm; the requested one is what the caller asked
        for. Recording only one of them has already made an arm unverifiable.

        input_sha256 — ties a report to exact bytes. A raw run file was once
        edited 16 minutes after being scored, which no mtime check catches once
        the file is copied or moved.
        """
        eff_hints = bool(self.use_dependency_relation_hints)
        meta: Dict[str, Any] = {
            "input_path": str(self._input_path) if self._input_path else None,
            "input_sha256": _file_sha256(self._input_path),
            # Resolved coreferences given in the task message (None = none).
            "coref_path": str(self.coref_path) if getattr(self, "coref_path", None) else None,
            "coref_sha256": _file_sha256(getattr(self, "coref_path", None)),
            "coref_sentences": len(getattr(self, "coref_map", {}) or {}),
            # ── the experimental arm ──
            "use_dependency_relation_hints": eff_hints,
            "hints_requested": bool(cfg.get("requested_hints")),
            # CoNLL-only now: the MoBiKo prompts cannot paste a relation schema
            # at all, so on a MoBiKo run this is always False.
            "include_relation_schema": bool(cfg.get("include_relation_schema")),
            # EFFECTIVE, not requested: which guidance the run actually had, and
            # from where. "guideline-free" is a claim about the run that must be
            # checkable from the output, not taken on trust from the launch command.
            "guideline_sections": cfg.get("n_guideline_sections"),
            "decision_support_sections": cfg.get("n_decision_support_sections"),
            "guideline_path": cfg.get("effective_guideline_path"),
            "guideline_search_registered": cfg.get("guideline_search_registered"),
            # Which relation vocabulary a run used is not recoverable from the
            # output alone once the guide can be swapped, so it is stamped here.
            "relation_guide_path": cfg.get("relation_guide_path"),
            "relation_guide_size": cfg.get("relation_guide_size"),
            # The narrative relation guideline in the prompts (None = none).
            "relation_guideline_path": cfg.get("relation_guideline_path"),
            "relation_guideline_hash": cfg.get("relation_guideline_hash"),
            "entity_types": cfg.get("entity_types"),
            # Which prompt templates the agents actually ran with. Two corpora with
            # structurally parallel but textually different prompts means a run is
            # only interpretable if this is recorded alongside the scores.
            "prompt_set": cfg.get("prompt_set"),
            # Whether the Critic and Adjudicator ran at all. A single-pass run and
            # a full run are different systems, not different settings, so this
            # must be recoverable from the output.
            "single_pass": bool(cfg.get("single_pass")),
            # WHICH PIPELINE SHAPE produced this record — "review" (Annotator ->
            # Critic reviews -> Adjudicator) or "blind_pair" (two Annotators and
            # a Critic annotate independently, then vote and adjudicate). These
            # are different experiments, not different settings, and the point
            # of building the second was to compare them on the same models and
            # the same guideline. Having the design itself be the one unstamped
            # variable would make two runs in one directory distinguishable only
            # by file name — exactly the failure the pinned config exists to end.
            "deliberation_mode": cfg.get("deliberation_mode"),
            # guideline_search off means the guideline was pasted in full and no
            # retrieval happened. Compliance with the search instruction varied
            # by model (490-690 calls per run on some, 0-2 on others), so
            # whether the tool was even offered has to be recoverable.
            "guideline_search_enabled": bool(cfg.get("guideline_search_enabled")),
            # How many neighbouring sentences each agent saw. The agent-agent
            # agreement number is only comparable to the two-human ceiling under
            # the humans' condition, and theirs was +/-1.
            "context_radius": cfg.get("context_radius"),
            # Changes what the vote treats as one mention, so two runs differing
            # only on this are not comparable.
            "nested_spans": bool(cfg.get("nested_spans")),
            "annotator_prompt": cfg.get("annotator_prompt"),
            "annotator_prompt_requested": cfg.get("annotator_prompt_requested"),
            "annotator_prompt_fn": cfg.get("annotator_prompt_fn"),
            "annotator_prompt_sha": cfg.get("annotator_prompt_sha"),
            # ── models, as keys AND as resolved ids ──
            "annotator_model": cfg.get("annotator_model"),
            "critic_model": cfg.get("critic_model"),
            "adjudicator_model": cfg.get("adjudicator_model"),
            "resolved_models": {
                role: (MODEL_ENDPOINTS.get(cfg.get(f"{role}_model")) or {}).get("model")
                for role in ("annotator", "critic", "adjudicator")
            },
            # ── decoding: determines whether logprob headroom exists at all,
            #    i.e. whether the RQ2 uncertainty signal is measurable ──
            "annotator_temperature": cfg.get("annotator_temperature"),
            "critic_temperature": cfg.get("critic_temperature"),
            "adjudicator_temperature": cfg.get("adjudicator_temperature"),
            "tool_choice": cfg.get("tool_choice"),
            "annotator_top_logprobs": ANNOTATOR_TOP_LOGPROBS,
            "critic_top_logprobs": CRITIC_TOP_LOGPROBS,
            "adjudicator_top_logprobs": ADJUDICATOR_TOP_LOGPROBS,
            # ── everything else that changes behaviour ──
            "max_rounds": cfg.get("max_rounds"),
            "strict_critic": bool(cfg.get("strict_critic")),
            "cold_start": bool(cfg.get("cold_start")),
            "use_precedent_memory": bool(cfg.get("use_precedent_memory")),
            "dependency_model": cfg.get("dependency_model") if eff_hints else None,
            # ── code + resources ──
            "git_commit": _code_version,
            "code_version_source": _code_version_source,
            # Decision table + entity guideline, in that order, as pasted into
            # the prompts (CoNLL: the guideline alone). The relation guideline
            # is hashed separately, as relation_guideline_hash.
            "guideline_sections_hash": cfg.get("guideline_sections_hash"),
            "schema_entity_types": len(_ALL_ENTITY_TYPES) or None,
        }
        if eff_hints != bool(cfg.get("requested_hints")):
            logger.warning(
                "Dependency hints requested=%s but EFFECTIVE=%s — the arm is %s. "
                "Both values are stamped into every record.",
                cfg.get("requested_hints"), eff_hints,
                "ON" if eff_hints else "OFF",
            )
        return meta

    # ─────────────────────── blind-pair orchestration ───────────────────────

    def _context_for(self, sentence: str) -> Dict[str, Any]:
        """The matched-condition context window, built lazily and cached.

        Mark and Davnah annotated one sentence at a time and could navigate to
        the previous and following sentences, so the agents get a +/-1 window —
        sentence-only would handicap them against the 0.497 ceiling and the whole
        abstract would over-inform them. Identical for every agent: an earlier
        design gave the abstract to the Critic alone, which made the three votes
        non-exchangeable and put a context confound on the
        Adjudicator-vs-majority comparison.
        """
        if getattr(self, "_ctx_window", None) is None:
            try:
                from abstract_context import ContextWindow
                self._ctx_window = ContextWindow(radius=self.context_radius)
                if not self._ctx_window.index.abstracts:
                    logger.warning(
                        "no abstracts loaded: every agent will see the sentence "
                        "alone, which is NOT the condition the human annotators "
                        "worked under and makes the agreement comparison to the "
                        "0.497 ceiling optimistic for the humans.")
            except Exception as exc:
                logger.warning("context window unavailable (%s); sentences will "
                               "be annotated without neighbours.", exc)
                self._ctx_window = False
        if not self._ctx_window:
            return {"before": [], "after": [], "window": sentence,
                    "n_before": 0, "n_after": 0}
        return self._ctx_window.for_sentence(sentence)

    def _blind_turn(self, agent, executor, message: str):
        """One annotating turn, returning (text, parsed output, turn record).

        Every blind-pair call goes through _run_agent_turn, so each inherits the
        TASK_PROMPT_SENTINEL tagging. That matters more here than in the review
        pipeline: the revision and adjudication messages embed parseable
        annotator JSON, which is exactly what silently disabled round 2 for
        months — is_termination_msg fired on the prompt's arrival and the turn
        ended before the model was invoked.
        """
        agent.reset()
        executor.reset()
        text, rec = self._run_agent_turn(agent, executor, message)
        return text, self._parse_annotator_output(text), rec

    @staticmethod
    def _entities_with_offsets(sentence: str, parsed) -> List[Dict[str, Any]]:
        """Parsed output -> span dicts the vote can cluster.

        Offsets are resolved here rather than trusted from the model: an LLM
        cannot count characters reliably, and _span_occurrences is deterministic
        and was verified bit-identical to the Adjudicator path on all 17,149
        entities of the archived runs. n_candidates is carried so a cautious
        analysis can decline to trust an ambiguous position.
        """
        out: List[Dict[str, Any]] = []
        if parsed is None:
            return out
        for e in parsed.entities or []:
            occ = _span_occurrences(sentence, e.text)
            out.append({
                "text": e.text,
                "entity_type": e.entity_type,
                "start": occ[0][0] if occ else None,
                "end": occ[0][1] if occ else None,
                "n_candidates": len(occ),
                "confidence": e.confidence,
            })
        return out

    def annotate_sentence_blind(self, sentence: str) -> DeliberationRecord:
        """Blind-pair pipeline for one sentence.

        Two Annotators and a Critic annotate INDEPENDENTLY — same model, same
        byte-identical prompt, same context, differing only by sampling. The
        Critic then sees the other two anonymised and shuffled, and revises. A
        majority vote over the three INDEPENDENT annotations and an Adjudicator
        both decide the contested spans, and both outputs are recorded.

        Why each piece is shaped this way:

        INDEPENDENCE. The review pipeline's Critic never commits before seeing
        the Annotator's answer, so it cannot be independent; measured, it
        challenges spans the Annotator was already less confident about (rho
        -0.09 to -0.28 in 17/17 runs) and adds +0.004 AUC over that confidence.
        Here all three commit blind first.

        THE REVISION IS THE ANCHORING MEASUREMENT. Keeping the Critic's blind
        annotation alongside its revised one makes the delta between them a
        measured quantity rather than an inference — which is the mechanism the
        paper would be claiming.

        THE VOTE USES THE BLIND TRIPLE, NOT THE REVISION. critic_revised has
        seen A and B, so including it would let one agent's view count twice and
        turn a 2-1 "majority" into an agent agreeing with itself.

        THE VOTE IS NOT A FALLBACK. On the archived K=10 draws a majority rule
        settles 96.6% of type disagreements and the no-majority case is 2.6% of
        mentions, so an Adjudicator that cannot beat a free deterministic rule is
        cost and opacity with no decision content. Both run on the same
        contested set so the comparison can be made against human gold.
        """
        from span_vote import summarise as _vote_summary
        from span_vote import vote as _vote

        record = DeliberationRecord(
            sentence=sentence,
            run_meta=dict(getattr(self, "run_meta", {}) or {}))
        t0 = time.perf_counter()
        ctx = self._context_for(sentence)
        task = self._build_blind_annotation_msg(sentence, ctx)
        _coref = _coref_block((getattr(self, "coref_map", None) or {}).get(sentence.strip(), []))
        if _coref:
            task += f"\n\n{_coref}"

        roles: Dict[str, Any] = {}
        usage: Dict[str, Any] = {}

        # ── 1-3. three independent annotations ──
        # Annotator A, Annotator B and the Critic are the SAME agent sampled
        # three times, because they carry an identical system prompt and receive
        # an identical task. Three separate agents would be three copies of one
        # configuration and would invite the illusion that they differ by more
        # than sampling.
        for role, agent, executor in (
            ("annotator_a", self.annotator, self.annotator_executor),
            ("annotator_b", self.annotator, self.annotator_executor),
            ("critic_blind", self.critic, self.critic_executor),
        ):
            text, parsed, turn = self._blind_turn(agent, executor, task)
            roles[role] = {
                "text": text,
                "parsed": parsed,
                "entities": self._entities_with_offsets(sentence, parsed),
                "parse_ok": parsed is not None,
            }
            usage[role] = turn["token_usage"]
            if role == "annotator_a":
                record.annotator_mean_logprob = turn.get("mean_logprob")
                record.annotator_mean_entropy = turn.get("mean_entropy")
            elif role == "critic_blind":
                record.critic_mean_logprob = turn.get("mean_logprob")
                record.critic_mean_entropy = turn.get("mean_entropy")
            record.messages.append(dict(turn, agent=role))
            logger.info("  [blind] %s: %s", role,
                        f"{len(roles[role]['entities'])} entities"
                        if parsed is not None else "PARSE FAILED")

        # ── 4. reveal A and B to the Critic, anonymised and shuffled ──
        # Seeded per sentence so a rerun of the same input reproduces the same
        # shuffle; derived from the sentence rather than a global counter so the
        # order does not depend on how many sentences preceded this one.
        rng = random.Random(hashlib.sha256(sentence.encode()).hexdigest())
        peer_pairs, peer_map = self._anonymise_annotations(
            [roles["annotator_a"]["text"], roles["annotator_b"]["text"]], rng)
        rev_msg = self._build_peer_revision_msg(
            sentence, roles["critic_blind"]["text"], peer_pairs, ctx)
        text, parsed, turn = self._blind_turn(
            self.critic, self.critic_executor, rev_msg)
        roles["critic_revised"] = {
            "text": text, "parsed": parsed,
            "entities": self._entities_with_offsets(sentence, parsed),
            "parse_ok": parsed is not None,
        }
        usage["critic_revised"] = turn["token_usage"]
        record.messages.append(dict(turn, agent="critic_revised"))

        # ── 5. majority vote over the three INDEPENDENT annotations ──
        triple = [roles[r]["entities"] for r in
                  ("annotator_a", "annotator_b", "critic_blind")]
        # A span whose offsets could not be resolved cannot be clustered. It is
        # dropped from the vote and counted, never silently discarded: an
        # unresolvable surface form is a hallucinated span and the strongest kind
        # of false positive.
        unresolved = sum(1 for spans in triple for e in spans
                         if e["start"] is None)
        voted = _vote([[e for e in spans if e["start"] is not None]
                       for spans in triple], n_annotators=3,
                      nested=self.nested_spans)

        # ── 6. Adjudicator on the contested mentions ──
        adj_pairs, adj_map = self._anonymise_annotations(
            [roles[r]["text"] for r in
             ("annotator_a", "annotator_b", "critic_blind")], rng)
        adj_msg = self._build_blind_adjudication_msg(
            sentence, adj_pairs, voted["contested"], ctx)
        adj_text, adj_parsed, adj_turn = self._blind_turn(
            self.adjudicator, self.adj_executor, adj_msg)
        usage["adjudicator"] = adj_turn["token_usage"]
        record.adjudicator_mean_logprob = adj_turn.get("mean_logprob")
        record.adjudicator_mean_entropy = adj_turn.get("mean_entropy")
        record.messages.append(dict(adj_turn, agent="adjudicator"))

        # The Adjudicator emits the adjudicator schema, not the annotator one.
        adj_out = self._parse_adjudicator_output(adj_text)

        # ── 7. assemble ──
        # final_entities stays the ADJUDICATED output so every existing eval
        # reads this record unchanged; majority_entities sits beside it. Neither
        # is privileged — the paper reports both, which is the point of running
        # both.
        if adj_out is not None:
            ents, rels = _assign_ids(list(adj_out.final_entities),
                                     list(adj_out.final_relations or []))
            record.final_entities = ents
            record.final_relations = [
                r.to_relation_annotation() if hasattr(r, "to_relation_annotation")
                else r for r in rels]
            record.flagged_for_human_review = list(
                adj_out.flagged_for_human_review or [])
            record.adjudication_status = "blind_pair"
        else:
            # Fall back to the vote rather than to nothing: a failed Adjudicator
            # parse must not cost the sentence, and the fallback is recorded so
            # it can be excluded from the Adjudicator-vs-vote comparison.
            record.final_entities = [
                EntityAnnotation(text=e["text"], entity_type=e["entity_type"],
                                 start=e["start"], end=e["end"])
                for e in voted["entities"]]
            record.adjudication_status = "blind_pair_adjudicator_parse_failed"
            logger.warning("  [blind] Adjudicator parse failed; "
                           "final_entities fall back to the majority vote")
        _fill_char_offsets(sentence, record.final_entities, record.final_relations)

        record.blind_pair = {
            "context": {"n_before": ctx["n_before"], "n_after": ctx["n_after"]},
            "annotations": {r: {"entities": roles[r]["entities"],
                                "parse_ok": roles[r]["parse_ok"]}
                            for r in roles},
            "majority": {"entities": voted["entities"],
                         "mentions": voted["mentions"],
                         "contested": voted["contested"],
                         "rule": voted["rule"],
                         "summary": _vote_summary(voted)},
            "unresolved_offsets": unresolved,
            # Who was which, so analysis can recover identity although no agent
            # could. Without this the anonymisation would also blind the
            # experimenter.
            "anonymisation": {"critic_revision": peer_map,
                              "adjudication": adj_map},
            "adjudicator_parse_ok": adj_out is not None,
        }
        record.rounds_used = 1
        # Fraction of mentions all three annotators agreed on completely. This
        # is the blind-pair analogue of an inter-annotator agreement rate and is
        # the number compared against the 0.497 two-human ceiling.
        _sm = _vote_summary(voted)
        record.agreement_score = (_sm["unanimous"] / _sm["mentions"]
                                  if _sm["mentions"] else None)

        total: Dict[str, Any] = {}
        for r in usage.values():
            self._add_usage(total, r)
        record.token_usage = {k: self._seal_usage(dict(v)) if isinstance(v, dict)
                              else v for k, v in usage.items()}
        record.token_usage["total"] = self._seal_usage(total)
        record.timing = {"total_s": round(time.perf_counter() - t0, 2),
                         "rounds": 1}

        sm = _vote_summary(voted)
        logger.info(
            "Done (blind) in %.1fs | %d mentions, %d unanimous, %d contested "
            "| majority %d entities, adjudicated %d | tokens %s [%s]",
            record.timing["total_s"], sm["mentions"], sm["unanimous"],
            len(voted["contested"]), len(voted["entities"]),
            len(record.final_entities),
            record.token_usage["total"].get("total_tokens"),
            ",".join(record.token_usage["total"].get("token_source") or ["?"]))
        return record

    def annotate_sentence(
        self,
        sentence: str,
        pre_identified_entities: Optional[List[dict]] = None,
    ) -> DeliberationRecord:
        """
        Run the full 3-agent deliberation on one sentence.

        Flow:
        1. Critic sends the task to the Annotator (initiates chat).
           Annotator generates its annotation once as the first reply.
           Critic reviews; says TERMINATE immediately if no critical issues.
           Otherwise Annotator revises and Critic re-reviews, up to max_rounds.
        2. Adjudicator receives the full Annotator↔Critic transcript
           and produces the final labels.
        """
        record = DeliberationRecord(sentence=sentence,
                                    run_meta=dict(getattr(self, "run_meta", {}) or {}))
        _sentence_t0 = time.perf_counter()

        # ── Build task message ────────────────────────────────
        task_msg = f'Annotate this sentence:\n\n"{sentence}"'
        _coref = _coref_block((getattr(self, "coref_map", None) or {}).get(sentence.strip(), []))
        if _coref:
            task_msg += f"\n\n{_coref}"
        if pre_identified_entities:
            task_msg += (
                f"\n\nPre-identified entities (verify types, find relations):\n"
                f"{json.dumps(pre_identified_entities, ensure_ascii=False, indent=2)}"
            )

        # Inject precedent context if the store has entries from earlier sentences
        precedent_block = (
            self.precedent_store.to_context_block(tool=self._precedent_tool)
            if self.precedent_store is not None else ""
        )
        if precedent_block:
            task_msg += f"\n\n{precedent_block}"

        # ── Phase 1: per-round Annotator → Critic deliberation ──
        # Each round runs two separate agent↔ToolExecutor chats so tool
        # results arrive as role="tool" messages and never appear as
        # conversation turns attributed to the counterpart agent.
        logger.info("Phase 1: Annotator ↔ Critic deliberation")

        deliberation_messages: List[Dict[str, Any]] = []
        last_annotator_out: Optional[AnnotatorOutput] = None
        last_critic_out: Optional[CriticOutput] = None
        last_annotator_text = ""
        last_critic_text = ""
        annotator_tokens: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        critic_tokens: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        round_timings: List[Dict[str, Any]] = []
        _phase1_t0 = time.perf_counter()

        for round_idx in range(self.max_rounds):
            # ── Annotator turn ────────────────────────────────
            if round_idx == 0:
                ann_msg = task_msg
            else:
                ann_msg = self._build_annotator_revision_msg(
                    sentence, last_annotator_text, last_critic_text,
                    pre_identified_entities,
                    guideline_search=self.run_meta.get("guideline_search_registered", False),
                )
            logger.info("  [round %d] Annotator …", round_idx + 1)
            ann_content, ann_record = self._run_agent_turn(self.annotator, self.annotator_executor, ann_msg)
            deliberation_messages.append(ann_record)
            # Record the Annotator's confidence on its initial annotation as the
            # H1' baseline — the first round that yields a logprob (normally
            # round 0, before any Critic influence).
            if record.annotator_mean_logprob is None:
                record.annotator_mean_logprob = ann_record.get("mean_logprob")
                record.annotator_mean_entropy = ann_record.get("mean_entropy")
            last_annotator_text = ann_content
            self._add_usage(annotator_tokens, ann_record["token_usage"])
            ann_elapsed = ann_record.get("elapsed_s", 0.0)
            logger.info("  [round %d] Annotator done in %.1fs", round_idx + 1, ann_elapsed)

            parsed_ann = self._parse_annotator_output(ann_content)
            if parsed_ann is not None:
                last_annotator_out = parsed_ann

            # Snapshot this turn WITH offsets. Recorded per round rather than
            # once at the end, because a later round can drop or relabel a span
            # and the question "what did the Annotator say before the Critic
            # spoke" then becomes unanswerable from the final state alone.
            _ann_round, _ = _resolve_round_spans(sentence, round_idx, parsed_ann, None)
            if _ann_round is not None:
                record.annotator_rounds.append(_ann_round)

            # Per-entity label-token confidence for the INITIAL annotation.
            # The capture buffer still holds this turn's tokens (the Critic turn
            # below resets it), so align them to the parsed entities now.
            if not record.annotator_entity_logprobs and parsed_ann is not None:
                _toks = last_content_token_logprobs()
                if _toks:
                    record.annotator_entity_logprobs = _per_entity_type_logprobs(
                        _toks, parsed_ann.entities
                    )

            # ── Single-pass: stop before the Critic is ever consulted ──
            # Placed here rather than after the loop so no Critic or Adjudicator
            # call is made at all -- this arm must cost one annotator call per
            # sentence, otherwise it is not the control it claims to be.
            if self.single_pass:
                logger.info("  single-pass: skipping Critic and Adjudicator")
                break

            # ── Critic turn ───────────────────────────────────
            # On re-reviews, give the Critic its own prior verdict so it stays
            # consistent and does not flip-flop on unchanged spans.
            # Optional (Option A): surface dependency-parser missing-relation
            # candidates for the CURRENT annotation so the Critic checks pairs
            # the Annotator left unlinked. Recomputed each round, so relations
            # added in a prior round drop off the list.
            relation_hint_block = self._relation_hint_block(sentence, last_annotator_out)
            crit_msg = self._build_critic_review_msg(
                sentence, ann_content,
                prev_critic_text=last_critic_text if round_idx > 0 else None,
                relation_hint_block=relation_hint_block,
            )
            logger.info("  [round %d] Critic …", round_idx + 1)
            crit_content, crit_record = self._run_agent_turn(self.critic, self.critic_executor, crit_msg)
            deliberation_messages.append(crit_record)
            last_critic_text = crit_content
            self._add_usage(critic_tokens, crit_record["token_usage"])
            crit_elapsed = crit_record.get("elapsed_s", 0.0)
            logger.info("  [round %d] Critic done in %.1fs", round_idx + 1, crit_elapsed)

            round_timings.append({
                "round": round_idx + 1,
                "annotator_s": ann_elapsed,
                "critic_s": crit_elapsed,
                "round_total_s": round(ann_elapsed + crit_elapsed, 2),
            })

            parsed_crit = self._parse_critic_output(crit_content)
            if parsed_crit is not None:
                last_critic_out = parsed_crit

            _, _crit_round = _resolve_round_spans(sentence, round_idx, None, parsed_crit)
            if _crit_round is not None:
                record.critic_rounds.append(_crit_round)

            # Per-span label-token confidence for the Critic's FIRST review, to
            # match annotator_entity_logprobs (also round 0). Later rounds see a
            # revised annotation, so pooling rounds would compare a first
            # opinion against a second one. The capture buffer still holds this
            # turn's tokens; the next Annotator turn resets it.
            if record.critic_mean_logprob is None:
                record.critic_mean_logprob = crit_record.get("mean_logprob")
                record.critic_mean_entropy = crit_record.get("mean_entropy")
            if not record.critic_entity_logprobs and parsed_crit is not None:
                _ctoks = last_content_token_logprobs()
                if _ctoks:
                    record.critic_entity_logprobs = _per_critic_label_logprobs(
                        _ctoks, parsed_crit
                    )

            if (
                last_critic_out is not None
                and not last_critic_out.disagreements
                and not last_critic_out.missing_annotations
            ):
                break

        phase1_s = round(time.perf_counter() - _phase1_t0, 2)
        record.rounds_used = round_idx + 1
        record.messages = deliberation_messages

        if last_annotator_out is None:
            repair_messages, repaired_text = self._repair_agent_json(
                requester=self.annotator_executor,
                producer=self.annotator,
                output_kind="Annotator",
                original_text=last_annotator_text,
                sentence=sentence,
            )
            if repair_messages:
                deliberation_messages.extend(repair_messages)
                last_annotator_out = self._parse_annotator_output(repaired_text)
                # A repaired annotation is still the Annotator's output. Leaving
                # it out would give every parse-failure record an empty
                # annotator_rounds, and analysis that keys on that field would
                # drop exactly the hardest sentences without saying so.
                _rep_round, _ = _resolve_round_spans(
                    sentence, len(record.annotator_rounds), last_annotator_out, None)
                if _rep_round is not None:
                    _rep_round["repaired"] = True
                    record.annotator_rounds.append(_rep_round)

        if last_annotator_out is None:
            record.adjudication_status = "annotator_parse_failed"
            record.adjudication_audit = self._base_adjudication_audit(
                "Annotator output missing, malformed, or schema-incomplete after one repair attempt."
            )
            record.agreement_score = None
            logger.info(
                "Done: 0 entities, 0 relations, agreement=None "
                "(annotator_parse_failed)"
            )
            return record

        if self.single_pass:
            # Same post-processing the adjudicated path applies, so the two arms
            # differ only in deliberation. Skipping the nested-entity rule here
            # would hand the full pipeline a precision advantage produced by a
            # deterministic filter rather than by the Critic.
            audit = self._base_adjudication_audit("single-pass: no Critic or Adjudicator")
            ents = list(last_annotator_out.entities)
            rels = [r for r in getattr(last_annotator_out, "relations", [])]
            ents, rels = _assign_ids(ents, rels)
            ents, rels = MultiAgentAnnotator._remove_nested_entities(ents, rels, audit)
            record.final_entities = ents
            record.final_relations = [
                r.to_relation_annotation() if hasattr(r, "to_relation_annotation") else r
                for r in rels
            ]
            _fill_char_offsets(sentence, record.final_entities, record.final_relations)
            record.flagged_for_human_review = list(
                getattr(last_annotator_out, "uncertain_cases", []) or [])
            record.adjudication_status = "single_pass"
            record.adjudication_audit = audit
            record.agreement_score = None
            record.rounds_used = 1
            record.timing = {"total_s": time.perf_counter() - _sentence_t0,
                             "phase1_s": time.perf_counter() - _phase1_t0,
                             "phase2_s": 0.0, "rounds": 1}
            # The single-pass arm makes no Critic or Adjudicator call, so their
            # zeros are genuine zeros, not unknowns — tagged "not_called" so the
            # distinction survives into the record and a cost comparison between
            # the arms cannot silently mix "free" with "unmeasured".
            _not_called = {"prompt_tokens": 0, "completion_tokens": 0,
                           "total_tokens": 0, "token_source": ["not_called"]}
            _sp_total: Dict[str, Any] = {}
            self._add_usage(_sp_total, annotator_tokens)
            record.token_usage = {
                "annotator": self._seal_usage(annotator_tokens),
                "critic": dict(_not_called),
                "adjudicator": dict(_not_called),
                "total": self._seal_usage(_sp_total),
            }
            logger.info("Done (single-pass): %d entities, %d relations",
                        len(record.final_entities), len(record.final_relations))
            return record

        if last_critic_out is None:
            repair_messages, repaired_text = self._repair_agent_json(
                requester=self.critic_executor,
                producer=self.critic,
                output_kind="Critic",
                original_text=last_critic_text,
                sentence=sentence,
                reference_annotation=last_annotator_out.model_dump_json(),
            )
            if repair_messages:
                deliberation_messages.extend(repair_messages)
                last_critic_out = self._parse_critic_output(repaired_text)
                # Same reasoning as the Annotator repair above: a critique that
                # only parsed after repair is still a critique, and omitting it
                # would leave critic_rounds silently short of a round.
                _, _rep_crit = _resolve_round_spans(
                    sentence, len(record.critic_rounds), None, last_critic_out)
                if _rep_crit is not None:
                    _rep_crit["repaired"] = True
                    record.critic_rounds.append(_rep_crit)

        # ── Phase 2: Adjudicator resolves ─────────────────────
        logger.info("Phase 2: Adjudicator resolving …")
        _phase2_t0 = time.perf_counter()

        # Build a condensed summary of the full deliberation trajectory:
        # final annotation + final critique + per-round dispute history.
        adjudicator_msg = self._build_adjudicator_summary(
            sentence, deliberation_messages
        )

        self.adjudicator.reset()
        self.adj_executor.reset()
        # The Adjudicator issues the labels that actually ship and get scored,
        # so its uncertainty is the one attached to the final decision. It runs
        # through initiate_chat rather than _run_agent_turn, so the capture
        # buffer has to be reset here explicitly.
        reset_logprob_capture()
        adj_result = self.adjudicator.initiate_chat(
            recipient=self.adj_executor,
            message=tag_task_prompt(adjudicator_msg),
            max_turns=self._adjudicator_max_turns(),
        )
        # Read the buffer NOW: the retry paths below issue further calls that
        # would overwrite it before parsed_adj exists.
        record.adjudicator_mean_logprob = last_content_mean_logprob()
        record.adjudicator_mean_entropy = last_content_mean_entropy()
        _adj_toks = last_content_token_logprobs()
        phase2_s = round(time.perf_counter() - _phase2_t0, 2)
        logger.info("  Adjudicator done in %.1fs", phase2_s)
        adjudicator_tokens = self._turn_usage(getattr(adj_result, "cost", {}))

        # Extract final output from adjudicator's last message
        adj_output = self._extract_last_json_with_keys(
            adj_result.chat_history, ADJUDICATOR_REQUIRED_KEYS
        )

        # Collect adjudicator messages (including tool calls to/from ToolExecutor)
        adj_messages = _collect_messages_with_tools(
            adj_result.chat_history, skip_first=True  # skip the task message we sent
        )
        record.messages.extend(adj_messages)

        # ── Parse and constrain final annotations ─────────────
        parsed_adj = None
        if adj_output:
            try:
                parsed_adj = AdjudicatorOutput.model_validate(adj_output)
            except ValidationError as e:
                logger.warning(f"AdjudicatorOutput validation error: {e}")

        if parsed_adj is not None and _adj_toks and not record.adjudicator_entity_logprobs:
            record.adjudicator_entity_logprobs = _per_entity_type_logprobs(
                _adj_toks, parsed_adj.final_entities
            )

        if parsed_adj is None:
            raw_adjudicator = self._last_agent_content(adj_messages, "Adjudicator")
            retry_mode = self._adjudicator_retry_mode(raw_adjudicator)
            if retry_mode == "generate":
                retry_messages, retry_text = self._retry_adjudicator_generation(
                    sentence, adjudicator_msg
                )
                if retry_messages:
                    record.messages.extend(retry_messages)
                    retry_raw = self._try_parse_json_with_keys(
                        retry_text, ADJUDICATOR_REQUIRED_KEYS
                    )
                    if retry_raw:
                        try:
                            parsed_adj = AdjudicatorOutput.model_validate(retry_raw)
                        except ValidationError as e:
                            logger.warning(f"Retried AdjudicatorOutput validation error: {e}")
            else:
                repair_messages, repaired_text = self._repair_agent_json(
                    requester=self.adj_executor,
                    producer=self.adjudicator,
                    output_kind="Adjudicator",
                    original_text=raw_adjudicator,
                    sentence=sentence,
                    reference_annotation=adjudicator_msg,
                )
                if repair_messages:
                    record.messages.extend(repair_messages)
                    repaired_raw = self._try_parse_json_with_keys(
                        repaired_text, ADJUDICATOR_REQUIRED_KEYS
                    )
                    if repaired_raw:
                        try:
                            parsed_adj = AdjudicatorOutput.model_validate(repaired_raw)
                        except ValidationError as e:
                            logger.warning(f"Repaired AdjudicatorOutput validation error: {e}")

        constrained = self._constrain_adjudicator_output(
            last_annotator_out, last_critic_out, parsed_adj
        )
        record.final_entities = constrained.final_entities
        record.final_relations = [
            r.to_relation_annotation() for r in constrained.final_relations
        ]
        _fill_char_offsets(sentence, record.final_entities, record.final_relations)
        record.flagged_for_human_review = constrained.flagged_for_human_review
        record.adjudication_status = constrained.status
        record.adjudication_audit = constrained.audit

        # ── Update precedent store from this sentence ─────────
        if self.precedent_store is not None and constrained.status not in ("annotator_parse_failed",):
            added_spans = self.precedent_store.add_from_adjudication(
                constrained, source_sentence=sentence
            )
            record.precedents_added = added_spans
            store_stats = self.precedent_store.stats()
            logger.info(
                f"Precedent store: {store_stats['authoritative_entities']} authoritative, "
                f"{store_stats['provisional_entities']} provisional, "
                f"{store_stats['total_applications']} total applications"
            )
            if self.precedent_store_path:
                self.precedent_store.save(self.precedent_store_path)

        # Track which precedents the Annotator applied in this sentence
        if self.precedent_store is not None and precedent_block and last_annotator_out:
            for entry in self.precedent_store.entity_entries:
                for ent in last_annotator_out.entities:
                    if self.precedent_store._overlap(ent.text, entry.span_text) >= 0.6:
                        if ent.entity_type == entry.entity_type:
                            if entry.span_text not in record.precedents_applied:
                                record.precedents_applied.append(entry.span_text)
                                entry.times_applied += 1

        # ── Post-process: flag relations between overlapping spans ─
        overlap_flags = self._find_overlap_relation_flags(
            record.final_entities, record.final_relations
        )
        if overlap_flags:
            seen_flags = {f.lower() for f in record.flagged_for_human_review}
            for flag in overlap_flags:
                if flag.lower() not in seen_flags:
                    record.flagged_for_human_review.append(flag)
                    seen_flags.add(flag.lower())

        # ── Compute agreement ─────────────────────────────────
        # Use the last round only (earlier disputes may have been resolved).
        # Denominator = Annotator's proposed items (entities + relations).
        # Disputes  = Critic's explicit disagreements + relations whose endpoints
        #             are disputed (entity-type changes cascade to their relations)
        #             + missing_annotations.
        # Score     = (proposed − disagreed) / (proposed + missing).

        if last_annotator_out and last_critic_out:
            entity_dispute_targets = {
                MultiAgentAnnotator._normalize_annotation_text(d.target)
                for d in last_critic_out.disagreements
                if d.target
            }
            n_proposed = len(last_annotator_out.entities) + len(last_annotator_out.relations)
            n_disagreed = len(last_critic_out.disagreements)
            # Count relations whose endpoints are disputed but weren't flagged directly.
            n_implicated_relations = sum(
                1 for r in last_annotator_out.relations
                if (
                    MultiAgentAnnotator._normalize_annotation_text(r.e1_text) in entity_dispute_targets
                    or MultiAgentAnnotator._normalize_annotation_text(r.e2_text) in entity_dispute_targets
                )
                and not any(
                    MultiAgentAnnotator._disagreement_matches_relation(d, r)
                    for d in last_critic_out.disagreements
                )
            )
            n_disagreed += n_implicated_relations
            n_missing = len(last_critic_out.missing_annotations)
            n_agreed = max(n_proposed - n_disagreed, 0)
            total_considered = n_proposed + n_missing
            record.agreement_score = (
                n_agreed / total_considered if total_considered > 0 else 1.0
            )
        elif last_critic_out:
            # No parseable annotator output — fall back to disagreement count
            n_agree = len(last_critic_out.agreements)
            n_disagree = len(last_critic_out.disagreements)
            n_missing = len(last_critic_out.missing_annotations)
            total = n_agree + n_disagree + n_missing
            record.agreement_score = n_agree / total if total > 0 else 1.0
        else:
            record.agreement_score = None

        total_tokens: Dict[str, Any] = {}
        for _role in (annotator_tokens, critic_tokens, adjudicator_tokens):
            self._add_usage(total_tokens, _role)
        record.token_usage = {
            "annotator": self._seal_usage(annotator_tokens),
            "critic": self._seal_usage(critic_tokens),
            "adjudicator": self._seal_usage(adjudicator_tokens),
            "total": self._seal_usage(total_tokens),
        }

        sentence_s = round(time.perf_counter() - _sentence_t0, 2)
        record.timing = {
            "total_s": sentence_s,
            "phase1_s": phase1_s,
            "phase2_s": phase2_s,
            "rounds": round_timings,
        }

        logger.info(
            f"Done in {sentence_s:.1f}s (phase1={phase1_s:.1f}s, phase2={phase2_s:.1f}s) | "
            f"{len(record.final_entities)} entities, "
            f"{len(record.final_relations)} relations, "
            f"agreement={record.agreement_score if record.agreement_score is None else f'{record.agreement_score:.2f}'} | "
            f"tokens — annotator: {annotator_tokens['total_tokens']} "
            f"(prompt {annotator_tokens['prompt_tokens']} + completion {annotator_tokens['completion_tokens']}), "
            f"critic: {critic_tokens['total_tokens']} "
            f"(prompt {critic_tokens['prompt_tokens']} + completion {critic_tokens['completion_tokens']}), "
            f"adjudicator: {adjudicator_tokens.get('total_tokens', 0)} "
            f"(prompt {adjudicator_tokens.get('prompt_tokens', 0)} + completion {adjudicator_tokens.get('completion_tokens', 0)}), "
            f"total: {total_tokens.get('total_tokens')} "
            f"[source: {','.join(sorted(total_tokens.get('token_source') or {'unavailable'}))}]"
        )
        return record

    def annotate_batch(
        self,
        sentences: List[str],
        pre_entities: Optional[List[Optional[List[dict]]]] = None,
        output_path: Optional[Path] = None,
        resume: bool = False,
        max_retries: int = 2,
    ) -> List[DeliberationRecord]:
        """Annotate a batch of sentences with JSONL output.

        When ``resume=True`` and ``output_path`` points to an existing file,
        sentences whose text already appears in that file are skipped and their
        records are prepended to the returned list.  The output file is left
        intact; new records are appended.  When ``resume=False`` (default) the
        output file is cleared before the first write.
        """
        # ── Resume: load already-completed records ────────────
        done_sentences: set[str] = set()
        records: List[DeliberationRecord] = []
        if resume and output_path and Path(output_path).exists():
            for line in Path(output_path).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = DeliberationRecord.model_validate_json(line)
                    done_sentences.add(rec.sentence)
                    records.append(rec)
                except Exception:
                    pass
            if done_sentences:
                logger.info(
                    "Resume: %d sentence(s) already done — skipping.", len(done_sentences)
                )
            # Retroactively fill any null offsets in already-completed records
            n_fixed = sum(
                1 for rec in records
                if _fill_char_offsets(rec.sentence, rec.final_entities, rec.final_relations)
            )
            if n_fixed and output_path:
                logger.info(
                    "Resume: filled missing offsets in %d record(s) — rewriting output file.",
                    n_fixed,
                )
                with Path(output_path).open("w", encoding="utf-8") as _f:
                    for rec in records:
                        _f.write(rec.model_dump_json() + "\n")
        elif output_path:
            Path(output_path).write_text("", encoding="utf-8")

        ents_list = pre_entities or [None] * len(sentences)
        _batch_t0 = time.perf_counter()
        sentence_timings: List[Dict[str, Any]] = []

        for i, (sent, ents) in enumerate(zip(sentences, ents_list)):
            if sent in done_sentences:
                logger.info(f"  [skip] Sentence {i+1}/{len(sentences)} already in output.")
                continue

            logger.info(f"\n{'#'*60}\n  Sentence {i+1}/{len(sentences)}\n{'#'*60}")
            logger.info(f"  {sent[:100]}...")

            record = None
            last_exc: Optional[Exception] = None
            _sent_t0 = time.perf_counter()
            for attempt in range(1, max_retries + 1):
                # Clear agent chat histories before each attempt; preserve the
                # precedent store so decisions from earlier sentences carry over.
                self.annotator.reset()
                self.critic.reset()
                self.adjudicator.reset()
                self.annotator_executor.reset()
                self.critic_executor.reset()
                self.adj_executor.reset()

                try:
                    # Dispatch on the pipeline shape. Hardcoding
                    # annotate_sentence here made annotate_sentence_blind
                    # unreachable from any batch run, so the blind design could
                    # be constructed, prompted and tested but never actually
                    # executed on a corpus.
                    if self.deliberation_mode == "blind_pair":
                        if ents:
                            # pre_identified_entities seeds the Annotator with
                            # spans to verify. Handing them to two "independent"
                            # annotators would make them agree because they were
                            # given the same answer, not because they judged
                            # alike — which is the one measurement this design
                            # exists to produce.
                            raise ValueError(
                                "pre_identified_entities is incompatible with "
                                "deliberation_mode=blind_pair: seeding the "
                                "annotators with the same spans manufactures "
                                "the agreement being measured.")
                        record = self.annotate_sentence_blind(sent)
                    else:
                        record = self.annotate_sentence(sent, ents)
                    break
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "Sentence %d/%d failed on attempt %d/%d: %s",
                        i + 1, len(sentences), attempt, max_retries, exc,
                    )
                    if attempt < max_retries:
                        logger.info("Retrying…")

            sent_elapsed = round(time.perf_counter() - _sent_t0, 2)

            if record is None:
                logger.error(
                    "Sentence %d/%d skipped after %d failed attempt(s) — "
                    "it will be retried when you resume. Last error: %s",
                    i + 1, len(sentences), max_retries, last_exc,
                )
                sentence_timings.append({
                    "index": i + 1,
                    "preview": sent[:60],
                    "elapsed_s": sent_elapsed,
                    "status": "failed",
                })
                continue  # not written to output, so --resume will retry it

            sentence_timings.append({
                "index": i + 1,
                "preview": sent[:60],
                "elapsed_s": sent_elapsed,
                "status": "ok",
            })
            records.append(record)

            if output_path:
                self._append_jsonl(record, output_path)

        # ── Batch timing summary ──────────────────────────────
        batch_elapsed = round(time.perf_counter() - _batch_t0, 2)
        if sentence_timings:
            logger.info("\n%s\n  TIMING SUMMARY\n%s", "=" * 60, "=" * 60)
            for st in sentence_timings:
                status_tag = "" if st["status"] == "ok" else "  [FAILED]"
                logger.info(
                    "  [%d/%d] %s…  %.1fs%s",
                    st["index"], len(sentences), st["preview"], st["elapsed_s"], status_tag,
                )
            ok_times = [st["elapsed_s"] for st in sentence_timings if st["status"] == "ok"]
            if ok_times:
                logger.info(
                    "  avg: %.1fs | min: %.1fs | max: %.1fs | total batch: %.1fs",
                    sum(ok_times) / len(ok_times), min(ok_times), max(ok_times), batch_elapsed,
                )

        return records

    # ── Helpers ────────────────────────────────────────────────

    @staticmethod
    def _try_parse_json(text: str) -> Optional[Dict]:
        # Remove thinking blocks
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        # Scan for all valid top-level JSON objects and return the last one.
        # Using raw_decode avoids the greedy-regex pitfall where multiple JSON
        # blocks in one string (e.g. a transcript) are merged into invalid JSON.
        decoder = json.JSONDecoder()
        last_obj = None
        i = 0
        while i < len(cleaned):
            if cleaned[i] == "{":
                try:
                    obj, end = decoder.raw_decode(cleaned, i)
                    if isinstance(obj, dict):
                        last_obj = obj
                    i = end
                    continue
                except json.JSONDecodeError:
                    pass
            i += 1
        return last_obj

    @staticmethod
    def _try_parse_json_with_keys(
        text: str,
        required_keys: set[str],
    ) -> Optional[Dict[str, Any]]:
        """
        Return the last parseable JSON object containing all required top-level
        keys. This prevents a malformed outer agent response from being reduced
        to a nested entity/relation fragment.
        """
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        decoder = json.JSONDecoder()
        last_obj = None
        i = 0
        while i < len(cleaned):
            if cleaned[i] == "{":
                try:
                    obj, end = decoder.raw_decode(cleaned, i)
                    if isinstance(obj, dict) and required_keys.issubset(obj.keys()):
                        last_obj = obj
                    i = end
                    continue
                except json.JSONDecodeError:
                    pass
            i += 1
        return last_obj

    @staticmethod
    def _extract_last_json(chat_history: list) -> Optional[Dict]:
        """Walk backward through chat history to find the last JSON output."""
        for msg in reversed(chat_history):
            content = msg.get("content", "")
            if not content:
                continue
            parsed = MultiAgentAnnotator._try_parse_json(content)
            if parsed and ("final_entities" in parsed or "entities" in parsed):
                return parsed
        return None

    @staticmethod
    def _extract_last_json_with_keys(
        chat_history: list,
        required_keys: set[str],
    ) -> Optional[Dict[str, Any]]:
        """Walk backward through chat history to find schema-complete JSON."""
        for msg in reversed(chat_history):
            content = msg.get("content", "")
            if not content:
                continue
            parsed = MultiAgentAnnotator._try_parse_json_with_keys(
                content, required_keys
            )
            if parsed is not None:
                return parsed
        return None

    @staticmethod
    def _parse_critic_output(text: str) -> Optional[CriticOutput]:
        raw = MultiAgentAnnotator._try_parse_json_with_keys(text, CRITIC_REQUIRED_KEYS)
        if raw is None:
            return None
        try:
            return CriticOutput.model_validate(raw)
        except ValidationError as e:
            logger.warning(f"CriticOutput validation failed: {e}")
            return None

    @staticmethod
    def _parse_adjudicator_output(text: str) -> Optional[AdjudicatorOutput]:
        raw = MultiAgentAnnotator._try_parse_json_with_keys(
            text, ADJUDICATOR_REQUIRED_KEYS
        )
        if raw is None:
            return None
        try:
            return AdjudicatorOutput.model_validate(raw)
        except ValidationError as e:
            logger.warning(f"AdjudicatorOutput validation failed: {e}")
            return None

    @staticmethod
    def _parse_annotator_output(text: str) -> Optional[AnnotatorOutput]:
        raw = MultiAgentAnnotator._try_parse_json_with_keys(
            text, ANNOTATOR_REQUIRED_KEYS
        )
        if raw is None:
            return None
        try:
            return AnnotatorOutput.model_validate(raw)
        except ValidationError as e:
            logger.warning(f"AnnotatorOutput validation failed: {e}")
            return None

    @staticmethod
    def _last_deliberation_outputs(
        deliberation_messages: List[Dict[str, Any]],
    ) -> Tuple[Optional[AnnotatorOutput], Optional[CriticOutput]]:
        """Return the final parseable Annotator and Critic outputs."""
        last_annotator_out = None
        last_critic_out = None
        for m in reversed(deliberation_messages):
            if m["agent"] == "Annotator" and last_annotator_out is None:
                last_annotator_out = MultiAgentAnnotator._parse_annotator_output(
                    m.get("content", "")
                )
            elif m["agent"] == "Critic" and last_critic_out is None:
                last_critic_out = MultiAgentAnnotator._parse_critic_output(
                    m.get("content", "")
                )
            if last_annotator_out is not None and last_critic_out is not None:
                break
        return last_annotator_out, last_critic_out

    @staticmethod
    def _last_agent_content(
        messages: List[Dict[str, Any]],
        agent_name: str,
    ) -> str:
        """Last message from ``agent_name`` with real content — skips a bare
        trailing "TERMINATE" (ag2's end-of-turn convention when the substantive
        reply was already sent in an earlier message), which would otherwise be
        picked up as "the content" and strip down to an empty string."""
        for m in reversed(messages):
            if m.get("agent") == agent_name:
                content = m.get("content", "") or ""
                if MultiAgentAnnotator._strip_terminate(content).strip():
                    return content
        return ""

    @staticmethod
    def _agent_turn_max_turns() -> int:
        """Max turns for a single agent↔ToolExecutor chat (tool batches + output)."""
        return 10

    @staticmethod
    def _strip_terminate(text: str) -> str:
        stripped = text.rstrip()
        if stripped.endswith("TERMINATE"):
            stripped = stripped[: -len("TERMINATE")].rstrip()
        return stripped

    # ── blind-pair task messages ────────────────────────────────────────────
    #
    # Every agent carries the SAME standalone annotator system prompt, so all
    # that distinguishes them is the task message — and in this design the
    # context in that task message is IDENTICAL for all four (Annotator A,
    # Annotator B, the Critic, the Adjudicator). The only thing separating the
    # two annotators is sampling.
    #
    # WHY UNIFORM. An earlier version gave the whole abstract to the Critic
    # alone, as a deliberate information asymmetry. Two things were wrong with
    # it. It made the three votes in the majority rule non-exchangeable, so a
    # 2-1 majority could mean "two less-informed agents outvote one
    # better-informed agent". And it put the Adjudicator-vs-majority-vote
    # comparison behind a confound: a context-equipped adjudicator beating a
    # context-free vote tells you nothing about adjudication.
    #
    # WHY A WINDOW AND NOT THE WHOLE ABSTRACT. Mark and Davnah annotated one
    # sentence at a time and could navigate to the previous and following
    # sentences. The headline number is agent-agent agreement against their
    # 0.497, so the agents have to work under their condition: sentence-only
    # handicaps them, the whole abstract over-informs them. The +/-1 window is
    # also ~121 tokens against ~2,700, which is why every agent can have it.

    @staticmethod
    def _build_blind_annotation_msg(
        sentence: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """The task for an annotator that has seen no other annotation.

        `context` is an abstract_context.ContextWindow.for_sentence() result.
        Neighbours are rendered as clearly-labelled context and the target is
        quoted on its own, because a window that does not say which sentence is
        the target invites annotation of the neighbours.
        """
        # This parameter used to be a bare abstract string. Passing one now
        # would reach context.get() and raise somewhere unhelpful, or worse be
        # silently falsy and drop the context for a whole run, so it is caught
        # here where the message names the fix.
        if isinstance(context, str):
            raise TypeError(
                "_build_blind_annotation_msg takes a ContextWindow."
                "for_sentence() dict, not an abstract string. The whole-abstract"
                " asymmetry was replaced by a uniform +/-1 sentence window.")
        msg = f'Annotate this sentence.\n\nSentence: "{sentence}"'
        if context and (context.get("before") or context.get("after")):
            msg += "\n\nSurrounding sentences, for reference only:"
            for s in context.get("before") or []:
                msg += f"\n  [before] {s}"
            msg += "\n  [THE SENTENCE TO ANNOTATE] (above)"
            for s in context.get("after") or []:
                msg += f"\n  [after] {s}"
            msg += (
                "\n\nUse these only to resolve what the sentence refers to. "
                "Annotate ONLY the sentence quoted above — spans that occur in "
                "the surrounding sentences are not part of your output."
            )
        return msg

    @staticmethod
    def _anonymise_annotations(texts: List[str],
                               rng: Optional["random.Random"] = None
                               ) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
        """Shuffle annotations and label them neutrally.

        Returns ([(label, text)], {label: original index}) so analysis can
        recover who produced which while the agent cannot.

        Both the shuffle and the neutral labels matter. Identity ("the Critic
        said") invites deference to whichever agent sounds authoritative, and a
        stable order invites deference to whatever comes first — the old
        Adjudicator prompt had both, telling it that agreement between a named
        Annotator and a named Critic should be "accepted unchanged".
        """
        order = list(range(len(texts)))
        (rng or random).shuffle(order)
        labels = [f"Annotation {chr(ord('A') + i)}" for i in range(len(texts))]
        pairs = [(labels[i], texts[order[i]]) for i in range(len(texts))]
        mapping = {labels[i]: order[i] for i in range(len(texts))}
        return pairs, mapping

    @staticmethod
    def _build_peer_revision_msg(
        sentence: str,
        own_annotation_text: str,
        peer_pairs: List[Tuple[str, str]],
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Reveal the peers' annotations and ask for a final one.

        WHAT THIS DELIBERATELY DOES NOT SAY, and why. The equivalent message in
        the review pipeline (_build_annotator_revision_msg) tells the model that
        the Critic "is a careful reviewer and its feedback is usually right",
        that applying its corrections "should be your default", and that keeping
        your own label means "conceding" and is allowed "only when you can
        justify it". That is an instruction to defer, with the burden of proof
        placed entirely on disagreement — a second, independent source of the
        conformity measured in those runs, alongside the structural anchoring of
        never committing before exposure. It plausibly explains why relabels in
        the revision round came out a coin flip: the model conceded whether or
        not the Critic was right.

        So here: peers rather than reviewers, no default in either direction,
        equal standing for changing and keeping, and disagreement framed as
        information about difficulty rather than evidence of error.

        No corpus statistic is quoted. Telling the model how often the human
        annotators disagree would make its behaviour partly a function of the
        number this pipeline exists to be compared against.
        """
        if isinstance(context, str):
            raise TypeError(
                "_build_peer_revision_msg takes a ContextWindow.for_sentence() "
                "dict, not an abstract string.")
        own = MultiAgentAnnotator._strip_terminate(own_annotation_text)
        msg = (
            f"You annotated the sentence below. {len(peer_pairs)} other annotator"
            f"{'s' if len(peer_pairs) != 1 else ''} annotated the same sentence "
            f"independently, working from the same guideline, without seeing your "
            f"annotation or each other's.\n\n"
            f'Sentence: "{sentence}"\n\n'
        )
        if context and (context.get("before") or context.get("after")):
            msg += "Surrounding sentences, for reference only:\n"
            for c in context.get("before") or []:
                msg += f"  [before] {c}\n"
            msg += "  [THE SENTENCE TO ANNOTATE] (above)\n"
            for c in context.get("after") or []:
                msg += f"  [after] {c}\n"
            msg += "\n"
        msg += f"Your annotation:\n{own}\n\n"
        for label, text in peer_pairs:
            msg += (f"{label} (another annotator, independent):\n"
                    f"{MultiAgentAnnotator._strip_terminate(text)}\n\n")
        msg += (
            "These are peers, not reviewers. Their annotations are no more and no "
            "less likely to be correct than yours, and you are not told which "
            "annotator produced which.\n\n"
            "Careful independent annotators disagree on a substantial share of "
            "spans in this domain. A disagreement tells you the span is difficult; "
            "it is not evidence that you were wrong.\n\n"
            "For each span or relation where you differ from a peer, decide what you "
            "now believe is correct on the evidence of the sentence and the "
            "guideline. Changing your label and keeping it are equally acceptable "
            "outcomes — choose because of the evidence, not in order to agree or "
            "in order to hold your ground. Where a peer annotated something you "
            "missed, include it only if you judge it genuinely present.\n\n"
            "List any span you remain unsure about in \"uncertain_cases\".\n\n"
            "Return your full final annotation in the same JSON format as before, "
            "including every entity and relation you would keep — not only the ones "
            "that changed."
        )
        return msg

    @staticmethod
    def _build_blind_adjudication_msg(
        sentence: str,
        annotation_pairs: List[Tuple[str, str]],
        contested: List[Dict[str, Any]],
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Put the contested mentions to the Adjudicator.

        `annotation_pairs` are the independent annotations, already shuffled and
        anonymised. `contested` is span_vote's contested list, each entry
        carrying the reasons it is contested and what was proposed.

        WHY THE CONTESTED LIST IS SPELLED OUT rather than left for the model to
        infer from the annotations. Three annotations of one sentence differ in
        ways that are tedious and error-prone to diff by eye, and an Adjudicator
        that misses a disagreement silently keeps one annotator's label by
        default — which is the deference this design exists to remove. Naming
        the disagreements also makes the Adjudicator's decisions directly
        comparable to the majority vote's on the same set.

        Support counts ARE shown. Withholding them would be odd given the
        annotations are all present and countable, and the system prompt tells
        the Adjudicator explicitly that a count is not the deciding
        consideration since it is available without a model call.
        """
        if isinstance(context, str):
            raise TypeError("_build_blind_adjudication_msg takes a "
                            "ContextWindow.for_sentence() dict, not a string.")
        msg = (
            f"{len(annotation_pairs)} annotators labelled this sentence "
            f"independently. Decide the spans they disagreed on.\n\n"
            f'Sentence: "{sentence}"\n\n'
        )
        if context and (context.get("before") or context.get("after")):
            msg += "Surrounding sentences, for reference only:\n"
            for c in context.get("before") or []:
                msg += f"  [before] {c}\n"
            msg += "  [THE SENTENCE BEING ANNOTATED] (above)\n"
            for c in context.get("after") or []:
                msg += f"  [after] {c}\n"
            msg += "\n"
        for label, text in annotation_pairs:
            msg += (f"{label} (annotator unidentified):\n"
                    f"{MultiAgentAnnotator._strip_terminate(text)}\n\n")

        if not contested:
            msg += ("The annotators agreed on every span. Return their agreed "
                    "annotation unchanged as \"final_entities\".")
            return msg

        msg += f"## Contested spans ({len(contested)})\n\n"
        for i, m in enumerate(contested, 1):
            why = ", ".join(m.get("contested_reasons") or [])
            msg += (f"{i}. {m.get('text')!r}  "
                    f"[{why}]  "
                    f"produced by {m.get('support')} of {m.get('n_annotators')}")
            types = m.get("types_proposed") or {}
            if len(types) > 1:
                msg += ("  types proposed: "
                        + ", ".join(f"{t} x{c}" for t, c in sorted(types.items())))
            elif types:
                msg += f"  type: {next(iter(types))}"
            msg += "\n"
        msg += (
            "\nFor each contested span decide, on the sentence and the "
            "guideline, what the correct annotation is — including whether the "
            "span should be annotated at all, and at what extent. Then return "
            "the COMPLETE annotation of the sentence: the uncontested spans "
            "unchanged, plus your decisions.\n\n"
            "Record one entry in \"disagreement_resolutions\" per contested "
            "span, and list in \"flagged_for_human_review\" any span the "
            "guideline does not settle."
        )
        return msg

    @staticmethod
    def _build_annotator_revision_msg(
        sentence: str,
        prev_annotation_text: str,
        critic_feedback_text: str,
        pre_identified_entities: Optional[List[dict]] = None,
        guideline_search: bool = False,
    ) -> str:
        check = ("check it with guideline_search or schema_lookup" if guideline_search
                 else "check it against the guidelines in your instructions")
        clean_ann = MultiAgentAnnotator._strip_terminate(prev_annotation_text)
        clean_crit = MultiAgentAnnotator._strip_terminate(critic_feedback_text)
        msg = (
            f"Revise your annotation in light of the Critic's feedback. The Critic is a "
            f"careful reviewer and its feedback is usually right, but not always.\n\n"
            f'Sentence: "{sentence}"\n\n'
            f"Your previous annotation:\n{clean_ann}\n\n"
            f"Critic's feedback:\n{clean_crit}\n\n"
            f"Consider each point and decide:\n"
            f"- Apply the corrections you agree with (fix the type, drop the span, or add "
            f"a missing entity/relation). This should be your default.\n"
            f"- If you have clear evidence that your original annotation was correct, you "
            f"may keep it instead of conceding — but only when you can justify it.\n\n"
            f"If a point is genuinely unclear, {check} before deciding.\n\n"
            f"For any span you keep against the Critic's objection, its \"reasoning\" field "
            f"must briefly cite the guideline step, schema rule, or sentence evidence that "
            f"supports keeping it.\n\n"
            f"Return your full revised annotation in the same JSON format as before "
            f"(include all entities and relations, not only the changed ones)."
        )
        if pre_identified_entities:
            msg += (
                f"\n\nPre-identified entities (verify types, find relations):\n"
                f"{json.dumps(pre_identified_entities, ensure_ascii=False, indent=2)}"
            )
        return msg

    def _relation_hint_block(
        self,
        sentence: str,
        parsed_ann: Optional[AnnotatorOutput],
    ) -> Optional[str]:
        """
        Build the dependency-parser missing-relation candidate block for the
        Critic (Option A). Returns None when the feature is off, the parser is
        unavailable, the annotation didn't parse, or no candidates were found.
        Never raises — hinting must not break the deliberation.
        """
        if (
            not self.use_dependency_relation_hints
            or self.relation_hinter is None
            or parsed_ann is None
        ):
            return None
        try:
            candidates = self.relation_hinter.find_missing_candidates(
                sentence, parsed_ann.entities, parsed_ann.relations
            )
            if not candidates:
                return None
            logger.info("  Dependency net: %d missing-relation candidate(s)", len(candidates))
            return self.relation_hinter.format_block(candidates)
        except Exception as exc:  # never let hinting break the run
            logger.warning("Dependency relation hinting failed: %s", exc)
            return None

    @staticmethod
    def _build_critic_review_msg(
        sentence: str,
        annotator_text: str,
        prev_critic_text: Optional[str] = None,
        relation_hint_block: Optional[str] = None,
    ) -> str:
        clean = MultiAgentAnnotator._strip_terminate(annotator_text)
        if prev_critic_text:
            prev_clean = MultiAgentAnnotator._strip_terminate(prev_critic_text)
            msg = (
                f"This is a RE-REVIEW. The Annotator has revised its annotation in "
                f"response to your previous review.\n\n"
                f'Sentence: "{sentence}"\n\n'
                f"Your previous review:\n{prev_clean}\n\n"
                f"Revised annotation to review now:\n{clean}\n\n"
                f"Stay consistent with your previous review — do not contradict your own "
                f"earlier verdicts without cause:\n"
                f"- Any label or relation you previously placed in \"agreements\" and that is "
                f"UNCHANGED must be agreed again. Do not re-open settled items.\n"
                f"- Only raise a disagreement about (a) an item that changed since your last "
                f"review, or (b) a genuinely new error you overlooked before.\n"
                f"- Check whether the Annotator addressed each of your previous "
                f"disagreements; if a fix is adequate, move it to \"agreements\".\n"
                f"- If you must reverse a previous verdict, say so explicitly in the "
                f"\"explanation\" and justify why your earlier judgement was wrong — never "
                f"flip silently on an unchanged span."
            )
        else:
            msg = (
                f"Review this annotation for the sentence below.\n\n"
                f'Sentence: "{sentence}"\n\n'
                f"Annotation:\n{clean}"
            )
        parsed = MultiAgentAnnotator._parse_annotator_output(clean)
        if parsed:
            low_conf: List[str] = []
            for e in parsed.entities:
                if e.confidence is not None and e.confidence < LOW_CONFIDENCE_THRESHOLD:
                    low_conf.append(
                        f'  - entity "{e.text}" ({e.entity_type}, conf={e.confidence:.2f})'
                    )
            for r in parsed.relations:
                if r.confidence is not None and r.confidence < LOW_CONFIDENCE_THRESHOLD:
                    low_conf.append(
                        f'  - relation "{r.describe()}"'
                        f" (conf={r.confidence:.2f})"
                    )
            if low_conf:
                msg += (
                    f"\n\nLow-confidence items (< {LOW_CONFIDENCE_THRESHOLD}) — check these first:\n"
                    + "\n".join(low_conf)
                )
        if relation_hint_block:
            msg += "\n\n" + relation_hint_block
        return msg

    @staticmethod
    def _sum_usage(cost: Dict[str, Any]) -> Dict[str, int]:
        """Sum prompt/completion tokens from an ag2 CostDict."""
        block = (cost or {}).get("usage_including_cached_inference", {})
        prompt = sum(v.get("prompt_tokens", 0) for v in block.values() if isinstance(v, dict))
        completion = sum(v.get("completion_tokens", 0) for v in block.values() if isinstance(v, dict))
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }

    @staticmethod
    def _add_usage(acc: Dict[str, Any], turn: Dict[str, Any]) -> None:
        """Accumulate one turn's usage into a per-role running total, in place.

        A field this turn could not report stays unknown instead of adding zero:
        once any turn in a role is unknown for a field, the role's total for that
        field becomes None. A per-sentence cost built by treating unknowns as
        free is worse than no figure at all, because it looks usable.

        `token_source` becomes the set of sources that contributed, so a total
        assembled from mixed sources is visibly mixed.
        """
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            # Three states, not two: absent (nothing added yet), present-and-None
            # (known unknown, and sticky), present-and-numeric (accumulating).
            # Collapsing the first two makes an empty accumulator refuse every
            # value it is given.
            if k in acc and acc[k] is None:
                continue
            v = turn.get(k)
            acc[k] = None if v is None else acc.get(k, 0) + v
        # `turn` is a single turn's usage (token_source a string) when called
        # from the round loop, and a whole role's accumulator (token_source a
        # set) when the roles are folded into the sentence total, so accept both.
        src = turn.get("token_source")
        if src:
            acc.setdefault("token_source", set())
            if isinstance(acc["token_source"], set):
                acc["token_source"].update(
                    {src} if isinstance(src, str) else set(src))

    @staticmethod
    def _seal_usage(acc: Dict[str, Any]) -> Dict[str, Any]:
        """Make an accumulator JSON-serialisable (the source set becomes a list)."""
        out = dict(acc)
        src = out.get("token_source")
        if isinstance(src, set):
            out["token_source"] = sorted(src) if src else ["unavailable"]
        elif src is None:
            out["token_source"] = ["unavailable"]
        return out

    @staticmethod
    def _turn_usage(cost: Dict[str, Any]) -> Dict[str, Any]:
        """Token usage for one turn, from the best source that has it.

        Three tiers, most to least authoritative, with the source recorded so a
        cost figure in a paper can say where it came from:

          api      the usage block on the response (needs
                   stream_options.include_usage, which the patched create asks
                   for). Both prompt and completion, exact.
          ag2      AG2's own cost accounting. What this used to use alone; it is
                   empty for any streamed response without the usage block, and
                   for any model missing from AG2's price table.
          streamed completion tokens counted off the captured logprob stream.
                   Exact for completion, silent on prompt, so prompt_tokens is
                   left None rather than 0 — an unknown prompt count must not
                   read as a free prompt.

        `token_source` is part of the record because the archived runs cannot be
        distinguished from genuinely free calls without it.
        """
        api = captured_usage()
        if api is not None:
            return {**api, "token_source": "api"}
        ag2 = MultiAgentAnnotator._sum_usage(cost)
        if ag2["prompt_tokens"] or ag2["completion_tokens"]:
            return {**ag2, "token_source": "ag2"}
        streamed = streamed_completion_tokens()
        if streamed:
            return {"prompt_tokens": None, "completion_tokens": streamed,
                    "total_tokens": None, "token_source": "streamed"}
        return {"prompt_tokens": None, "completion_tokens": None,
                "total_tokens": None, "token_source": "unavailable"}

    def _run_agent_turn(
        self,
        agent: ConversableAgent,
        executor: ConversableAgent,
        message: str,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Run one agent turn against its dedicated executor.

        Resets both agents so each round starts with a clean history and tool
        results arrive as role="tool" messages, not as counterpart conversation
        turns. All tool calls from the turn are folded into a single record
        message keyed by agent name.

        Returns (last_content, record_message).  record_message includes a
        ``token_usage`` key with prompt/completion/total counts for the turn.
        """
        agent.reset()
        executor.reset()
        reset_logprob_capture()
        _t0 = time.perf_counter()
        chat = agent.initiate_chat(
            recipient=executor,
            message=tag_task_prompt(message),
            max_turns=self._agent_turn_max_turns(),
        )
        elapsed_s = time.perf_counter() - _t0
        mean_logprob = last_content_mean_logprob()
        mean_entropy = last_content_mean_entropy()
        logger.info(
            "  [%s] mean_logprob=%s mean_entropy=%s (captured %d stream(s))",
            agent.name,
            f"{mean_logprob:.4f}" if mean_logprob is not None else "None",
            f"{mean_entropy:.4f}" if mean_entropy is not None else "None",
            len(_logprob_streams()),
        )
        all_msgs = _collect_messages_with_tools(chat.chat_history, skip_first=True)

        agent_name = agent.name
        last_content = ""
        for msg in reversed(all_msgs):
            # A bare trailing "TERMINATE" (no other content) is ag2's end-of-turn
            # signal, not the substantive reply — the real content is in an
            # earlier message. Without this check it gets picked up here, then
            # _strip_terminate() downstream reduces it to "", handing the next
            # agent (Critic's review, or the Annotator's own revision prompt) a
            # blank "Annotation:"/"previous annotation" — see _strip_terminate.
            if (msg["agent"] == agent_name
                    and self._strip_terminate(msg["content"]).strip()):
                last_content = msg["content"]
                break

        all_tool_calls: List[Dict[str, Any]] = []
        for msg in all_msgs:
            if msg["agent"] == agent_name:
                all_tool_calls.extend(msg.get("tool_calls", []))

        return last_content, {
            "agent": agent_name,
            "content": last_content,
            "tool_calls": all_tool_calls,
            "token_usage": self._turn_usage(getattr(chat, "cost", {})),
            "elapsed_s": round(elapsed_s, 2),
            "mean_logprob": mean_logprob,
            "mean_entropy": mean_entropy,
        }

    @staticmethod
    def _adjudicator_max_turns() -> int:
        """Initial adjudication needs room for one tool exchange and final JSON."""
        return 6

    @staticmethod
    def _adjudicator_retry_mode(raw_adjudicator: str) -> str:
        return "repair" if raw_adjudicator.strip() else "generate"

    @staticmethod
    def _adjudicator_generation_retry_prompt(
        sentence: str,
        adjudicator_summary: str,
    ) -> str:
        return f"""\
You did not return the required final adjudication JSON.
Produce the final annotation now using the Annotator/Critic context below.
Return JSON only, with no markdown and no commentary.
End your message with TERMINATE on its own line.

Required JSON fields:
- final_entities
- final_relations
- disagreement_resolutions
- flagged_for_human_review

Sentence:
"{sentence}"

Annotator/Critic context:
{adjudicator_summary}
"""

    @staticmethod
    def _json_repair_prompt(
        output_kind: str,
        original_text: str,
        sentence: str,
        reference_annotation: Optional[str] = None,
    ) -> str:
        schemas = {
            "Annotator": """
Return exactly this JSON shape:
{
  "entities": [],
  "relations": [],
  "uncertain_cases": [],
  "reasoning": ""
}
""",
            "Critic": """
Return exactly this JSON shape:
{
  "agreements": [{"target": "span text", "label": "TYPE"}],
  "disagreements": [],
  "missing_annotations": [],
  "reasoning": ""
}
""",
            "Adjudicator": """
Return exactly this JSON shape:
{
  "final_entities": [],
  "final_relations": [],
  "disagreement_resolutions": [],
  "flagged_for_human_review": []
}
""",
        }
        reference = (
            f"\nReference annotation/review context:\n{reference_annotation}\n"
            if reference_annotation
            else ""
        )
        return f"""\
Your previous {output_kind} output was not parseable as the required JSON schema.
Repair syntax and schema only. Do not add new reasoning, labels, spans, or relations.
Return JSON only, with no markdown and no commentary.

Sentence:
"{sentence}"
{reference}
Required schema:
{schemas[output_kind]}
Previous output to repair:
{original_text}
"""

    def _repair_agent_json(
        self,
        requester: ConversableAgent,
        producer: ConversableAgent,
        output_kind: str,
        original_text: str,
        sentence: str,
        reference_annotation: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Ask the producing agent for one JSON-only repair response."""
        prompt = self._json_repair_prompt(
            output_kind,
            original_text,
            sentence,
            reference_annotation=reference_annotation,
        )
        try:
            repair_result = requester.initiate_chat(
                recipient=producer,
                message=prompt,
                max_turns=2,
            )
        except Exception as e:
            logger.warning(f"{output_kind} JSON repair failed to run: {e}")
            return [], ""

        repair_messages = _collect_messages_with_tools(
            repair_result.chat_history, skip_first=True
        )
        repaired_text = self._last_agent_content(repair_messages, output_kind)
        return repair_messages, repaired_text

    def _retry_adjudicator_generation(
        self,
        sentence: str,
        adjudicator_summary: str,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Ask Adjudicator to generate final JSON when no output was produced."""
        prompt = self._adjudicator_generation_retry_prompt(
            sentence, adjudicator_summary
        )
        try:
            retry_result = self.adj_executor.initiate_chat(
                recipient=self.adjudicator,
                message=prompt,
                max_turns=2,
            )
        except Exception as e:
            logger.warning(f"Adjudicator generation retry failed to run: {e}")
            return [], ""

        retry_messages = _collect_messages_with_tools(
            retry_result.chat_history, skip_first=True
        )
        retry_text = self._last_agent_content(retry_messages, "Adjudicator")
        return retry_messages, retry_text

    @staticmethod
    def _base_adjudication_audit(warning: str) -> Dict[str, Any]:
        return {
            "preserved_consensus": [],
            "allowed_changes": [],
            "rejected_changes": [],
            "human_review_flags": [],
            "warnings": [warning],
        }

    @staticmethod
    def _has_clear_guideline_reference(guideline_reference: str) -> bool:
        ref = re.sub(r"\s+", " ", (guideline_reference or "").strip()).lower()
        placeholder_refs = {
            "",
            "n/a",
            "na",
            "none",
            "null",
            "unknown",
            "unclear",
            "not cited",
            "not provided",
            "not specified",
            "no citation",
            "no guideline citation",
        }
        return ref not in placeholder_refs

    @staticmethod
    def _remove_nested_entities(
        entities: List[EntityAnnotation],
        relations: List[RelationFlat],
        audit: Dict[str, Any],
    ) -> Tuple[List[EntityAnnotation], List[RelationFlat]]:
        """
        Drop entities whose text is strictly contained within a longer co-annotated
        entity span (e.g. "limited" inside "limited information").  Relations that
        reference a dropped entity are also removed.

        When offsets are available the containment check uses character positions;
        otherwise it falls back to substring matching.
        """
        def _is_contained(short: EntityAnnotation, long: EntityAnnotation) -> bool:
            ts, tl = short.text.lower().strip(), long.text.lower().strip()
            if ts == tl:
                return False
            if all(x is not None for x in (short.start, short.end, long.start, long.end)):
                return long.start <= short.start and short.end <= long.end  # type: ignore[operator]
            return ts in tl

        dropped: set[str] = set()
        for i, e1 in enumerate(entities):
            for e2 in entities[i + 1:]:
                if _is_contained(e1, e2):
                    k = MultiAgentAnnotator._normalize_annotation_text(e1.text)
                    if k not in dropped:
                        dropped.add(k)
                        audit["warnings"].append(
                            f'entity "{e1.text}" removed (nested inside "{e2.text}")'
                        )
                elif _is_contained(e2, e1):
                    k = MultiAgentAnnotator._normalize_annotation_text(e2.text)
                    if k not in dropped:
                        dropped.add(k)
                        audit["warnings"].append(
                            f'entity "{e2.text}" removed (nested inside "{e1.text}")'
                        )

        if not dropped:
            return entities, relations

        clean_entities = [
            e for e in entities
            if MultiAgentAnnotator._normalize_annotation_text(e.text) not in dropped
        ]
        clean_relations = [
            r for r in relations
            if MultiAgentAnnotator._normalize_annotation_text(r.e1_text) not in dropped
            and MultiAgentAnnotator._normalize_annotation_text(r.e2_text) not in dropped
        ]
        for r in relations:
            e1k = MultiAgentAnnotator._normalize_annotation_text(r.e1_text)
            e2k = MultiAgentAnnotator._normalize_annotation_text(r.e2_text)
            if e1k in dropped or e2k in dropped:
                audit["warnings"].append(
                    f'relation "{r.describe()}" removed '
                    "(endpoint was a nested entity)"
                )
        return clean_entities, clean_relations

    @staticmethod
    def _find_overlap_relation_flags(
        final_entities: List[EntityAnnotation],
        final_relations: List[RelationAnnotation],
    ) -> List[str]:
        """
        Return flag strings for every relation whose two endpoints have
        overlapping or nested character spans.

        Uses character offsets when both entities have them; falls back to
        text-containment (one span text is a substring of the other) when
        offsets are absent.
        """
        def _overlaps(a: EntityAnnotation, b: EntityAnnotation) -> bool:
            if all(x is not None for x in (a.start, a.end, b.start, b.end)):
                return a.start < b.end and b.start < a.end  # type: ignore[operator]
            ta = a.text.lower().strip()
            tb = b.text.lower().strip()
            return ta != tb and (ta in tb or tb in ta)

        overlapping: set[tuple[str, str]] = set()
        for i, e1 in enumerate(final_entities):
            for e2 in final_entities[i + 1:]:
                if _overlaps(e1, e2):
                    key = (
                        min(e1.text.lower(), e2.text.lower()),
                        max(e1.text.lower(), e2.text.lower()),
                    )
                    overlapping.add(key)

        flags = []
        for rel in final_relations:
            t1, t2 = rel.e1.text.lower(), rel.e2.text.lower()
            if (min(t1, t2), max(t1, t2)) in overlapping:
                flags.append(
                    f'Relation between overlapping spans: '
                    f'"{rel.e1.text}" -{rel.relation}-> "{rel.e2.text}"'
                )
        return flags

    @staticmethod
    def _human_review_flags(
        annotator: AnnotatorOutput,
        critic: Optional[CriticOutput],
        adjudicator: Optional[AdjudicatorOutput],
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        flags: List[str] = []
        provenance: List[Dict[str, Any]] = []
        seen: set[str] = set()

        def add_flag(text: str, source: str) -> None:
            flag = re.sub(r"\s+", " ", (text or "").strip())
            if not flag:
                return
            key = flag.lower()
            if key in seen:
                for item in provenance:
                    if item["flag"].lower() == key and source not in item["sources"]:
                        item["sources"].append(source)
                return
            seen.add(key)
            flags.append(flag)
            provenance.append({"flag": flag, "sources": [source]})

        for case in annotator.uncertain_cases:
            add_flag(case, "annotator_uncertain_case")

        for entity in annotator.entities:
            if entity.confidence is not None and entity.confidence < LOW_CONFIDENCE_THRESHOLD:
                add_flag(
                    f'"{entity.text}" ({entity.entity_type},'
                    f" confidence={entity.confidence:.2f})",
                    "low_confidence",
                )
        for rel in annotator.relations:
            if rel.confidence is not None and rel.confidence < LOW_CONFIDENCE_THRESHOLD:
                add_flag(
                    f'"{rel.describe()}"'
                    f" (confidence={rel.confidence:.2f})",
                    "low_confidence",
                )

        if adjudicator is not None:
            for flag in adjudicator.flagged_for_human_review:
                add_flag(flag, "adjudicator_flag")

        if critic is not None:
            for disagreement in critic.disagreements:
                if disagreement.severity.strip().lower() != "critical":
                    continue
                if MultiAgentAnnotator._has_clear_guideline_reference(
                    disagreement.guideline_reference
                ):
                    continue
                flag = disagreement.target or disagreement.explanation
                if flag:
                    add_flag(flag, "critic_critical_no_guideline")

        return flags, provenance

    @staticmethod
    def _normalize_annotation_text(text: str) -> str:
        """Normalize spans and free-text Critic targets for exact matching."""
        text = (text or "").strip().strip("\"'`")
        return re.sub(r"\s+", " ", text).lower()

    @staticmethod
    def _relation_slot(rel: RelationFlat) -> Tuple[str, str]:
        """Relation identity slot for replacing relation/type decisions."""
        return (
            MultiAgentAnnotator._normalize_annotation_text(rel.e1_text),
            MultiAgentAnnotator._normalize_annotation_text(rel.e2_text),
        )

    @staticmethod
    def _relation_key(rel: RelationFlat) -> Tuple[str, str, str, str, str, str]:
        # The property is part of what a relation says, so the Adjudicator
        # changing it is a change like any other: accepted when the Critic
        # disputed that relation, rejected when it did not.
        return (
            MultiAgentAnnotator._normalize_annotation_text(rel.relation),
            MultiAgentAnnotator._normalize_annotation_text(rel.e1_text),
            MultiAgentAnnotator._normalize_annotation_text(rel.e1_type),
            MultiAgentAnnotator._normalize_annotation_text(rel.e2_text),
            MultiAgentAnnotator._normalize_annotation_text(rel.e2_type),
            rel.property,
        )

    @staticmethod
    def _target_matches_relation(target: str, rel: RelationFlat) -> bool:
        target_norm = MultiAgentAnnotator._normalize_annotation_text(target)
        if not target_norm:
            return False

        e1 = MultiAgentAnnotator._normalize_annotation_text(rel.e1_text)
        e2 = MultiAgentAnnotator._normalize_annotation_text(rel.e2_text)
        relation = MultiAgentAnnotator._normalize_annotation_text(rel.relation)
        descriptors = {
            f"{e1} {relation} {e2}",
            f"{e1} -> {relation} -> {e2}",
            f"{relation}: {e1} -> {e2}",
        }
        if target_norm in descriptors:
            return True
        return e1 in target_norm and e2 in target_norm and relation in target_norm

    @staticmethod
    def _disagreement_matches_relation(
        disagreement: CriticDisagreement,
        rel: RelationFlat,
    ) -> bool:
        target_norm = MultiAgentAnnotator._normalize_annotation_text(
            disagreement.target
        ).replace("→", "->")
        if not target_norm:
            return False

        e1 = MultiAgentAnnotator._normalize_annotation_text(rel.e1_text)
        e2 = MultiAgentAnnotator._normalize_annotation_text(rel.e2_text)
        relation = MultiAgentAnnotator._normalize_annotation_text(rel.relation)
        annotator_label = MultiAgentAnnotator._normalize_annotation_text(
            disagreement.annotator_label
        )
        proposed_label = MultiAgentAnnotator._normalize_annotation_text(
            disagreement.proposed_label
        )

        if MultiAgentAnnotator._target_matches_relation(disagreement.target, rel):
            return True

        endpoints_match = e1 in target_norm and e2 in target_norm
        label_matches_relation = annotator_label == relation
        invalid_relation = proposed_label == "invalid" and label_matches_relation
        return endpoints_match and (label_matches_relation or invalid_relation)

    @staticmethod
    def _sync_relation_endpoint_types(
        rel: RelationFlat,
        final_entity_type_by_text: Dict[str, str],
    ) -> RelationFlat:
        updates: Dict[str, str] = {}
        e1_key = MultiAgentAnnotator._normalize_annotation_text(rel.e1_text)
        e2_key = MultiAgentAnnotator._normalize_annotation_text(rel.e2_text)
        if e1_key in final_entity_type_by_text:
            updates["e1_type"] = final_entity_type_by_text[e1_key]
        if e2_key in final_entity_type_by_text:
            updates["e2_type"] = final_entity_type_by_text[e2_key]
        return rel.model_copy(update=updates) if updates else rel

    @staticmethod
    def _constrain_adjudicator_output(
        annotator: AnnotatorOutput,
        critic: Optional[CriticOutput],
        adjudicator: Optional[AdjudicatorOutput],
    ) -> ConstrainedAdjudication:
        """
        Enforce the adjudicator's authority boundary:
        keep Annotator/Critic consensus, resolve only final Critic disputes,
        and add only final Critic missing annotations.
        """
        audit: Dict[str, Any] = {
            "preserved_consensus": [],
            "allowed_changes": [],
            "rejected_changes": [],
            "human_review_flags": [],
            "warnings": [],
        }
        human_review_flags, human_review_provenance = (
            MultiAgentAnnotator._human_review_flags(annotator, critic, adjudicator)
        )
        audit["human_review_flags"] = human_review_provenance

        if critic is None or adjudicator is None:
            missing_agent = "Critic" if critic is None else "Adjudicator"
            audit["warnings"].append(
                f"{missing_agent} output missing or unparseable; kept final "
                "Annotator output unchanged.")
            entities, relations = _assign_ids(list(annotator.entities),
                                              list(annotator.relations))
            return ConstrainedAdjudication(
                final_entities=entities,
                final_relations=relations,
                flagged_for_human_review=human_review_flags,
                status=("critic_missing_fallback" if critic is None
                        else "adjudicator_parse_failed"),
                audit=audit,
            )

        disagreement_targets = {
            MultiAgentAnnotator._normalize_annotation_text(d.target)
            for d in critic.disagreements
            if d.target
        }
        missing_by_text = {
            MultiAgentAnnotator._normalize_annotation_text(m.text): m
            for m in critic.missing_annotations
            if m.text
        }

        # Entities are keyed (text, k), the k-th mention of that text, so two
        # "elevation" mentions — one per site — stay two (see _entity_keys).
        # The Adjudicator's k-th "elevation" is taken to be the Annotator's k-th.
        ann_entities = list(annotator.entities)
        ann_keys = _entity_keys(ann_entities)
        annotator_entities_by_key = dict(zip(ann_keys, ann_entities))
        entity_order = list(ann_keys)
        final_entities_by_key = dict(annotator_entities_by_key)

        for key, entity in annotator_entities_by_key.items():
            if key[0] not in disagreement_targets:
                audit["preserved_consensus"].append(
                    f'entity "{entity.text}": {entity.entity_type}'
                )

        adj_entities = list(adjudicator.final_entities)
        adj_keys = _entity_keys(adj_entities)
        for adj_entity, key in zip(adj_entities, adj_keys):
            original = annotator_entities_by_key.get(key)

            if original is not None:
                if key[0] in disagreement_targets:
                    final_entities_by_key[key] = adj_entity
                    if original.entity_type != adj_entity.entity_type:
                        audit["allowed_changes"].append(
                            f'entity "{adj_entity.text}": '
                            f"{original.entity_type} -> {adj_entity.entity_type}"
                        )
                    continue

                if original.entity_type != adj_entity.entity_type:
                    audit["rejected_changes"].append(
                        f'entity "{adj_entity.text}": '
                        f"{original.entity_type} -> {adj_entity.entity_type} "
                        "(not in final Critic disagreements)"
                    )
                continue

            missing = missing_by_text.get(key[0])
            if missing is not None and adj_entity.entity_type == missing.entity_type:
                final_entities_by_key[key] = adj_entity
                entity_order.append(key)
                audit["allowed_changes"].append(
                    f'entity "{adj_entity.text}" added as {adj_entity.entity_type} '
                    "(final Critic missing annotation)"
                )
            elif missing is not None:
                audit["rejected_changes"].append(
                    f'entity "{adj_entity.text}" add as {adj_entity.entity_type} '
                    f"rejected; final Critic proposed {missing.entity_type}"
                )
            else:
                audit["rejected_changes"].append(
                    f'entity "{adj_entity.text}" add as {adj_entity.entity_type} '
                    "(not in final Critic missing annotations)"
                )

        # Drop disputed entities the Adjudicator chose not to re-include.
        # This handles span-split corrections (e.g. "warmer lakes" → "lakes")
        # where the Adjudicator replaces the compound span with a different-text
        # entity instead of relabelling the same span.
        adj_key_set = set(adj_keys)
        for key in list(entity_order):
            if (key[0] in disagreement_targets and key in final_entities_by_key
                    and key not in adj_key_set):
                entity = final_entities_by_key.pop(key)
                entity_order.remove(key)
                audit["allowed_changes"].append(
                    f'entity "{entity.text}" removed '
                    "(disputed, Adjudicator replaced with different span)"
                )

        final_type_by_key = {k: final_entities_by_key[k].entity_type for k in entity_order}

        # A relation's slot is the pair of mentions it connects, resolved in the
        # list it came from: by id where it names one, else by text.
        def ann_slot(r: RelationFlat):
            return (_endpoint_key(r.e1_text, r.e1_id, ann_entities, ann_keys),
                    _endpoint_key(r.e2_text, r.e2_id, ann_entities, ann_keys))

        def adj_slot(r: RelationFlat):
            return (_endpoint_key(r.e1_text, r.e1_id, adj_entities, adj_keys),
                    _endpoint_key(r.e2_text, r.e2_id, adj_entities, adj_keys))

        def synced(r: RelationFlat, slot) -> RelationFlat:
            updates: Dict[str, str] = {}
            if slot[0] in final_type_by_key:
                updates["e1_type"] = final_type_by_key[slot[0]]
            if slot[1] in final_type_by_key:
                updates["e2_type"] = final_type_by_key[slot[1]]
            return r.model_copy(update=updates) if updates else r

        annotator_relations_by_slot = {ann_slot(r): r for r in annotator.relations}
        disputed_relation_slots = {
            ann_slot(r)
            for r in annotator.relations
            if any(
                MultiAgentAnnotator._disagreement_matches_relation(d, r)
                for d in critic.disagreements
            ) or (
                MultiAgentAnnotator._normalize_annotation_text(r.e1_text) in disagreement_targets
                or MultiAgentAnnotator._normalize_annotation_text(r.e2_text) in disagreement_targets
            )
        }

        relation_order = [ann_slot(r) for r in annotator.relations
                          if ann_slot(r) not in disputed_relation_slots]
        final_relations_by_slot = {
            ann_slot(r): synced(r, ann_slot(r))
            for r in annotator.relations
            if ann_slot(r) not in disputed_relation_slots
        }

        for slot, relation in final_relations_by_slot.items():
            audit["preserved_consensus"].append(f'relation "{relation.describe()}"')

        for adj_relation in adjudicator.final_relations:
            slot = adj_slot(adj_relation)
            synced_adj_relation = synced(adj_relation, slot)
            original = annotator_relations_by_slot.get(slot)
            current = final_relations_by_slot.get(slot)

            if original is not None:
                if slot in disputed_relation_slots:
                    final_relations_by_slot[slot] = synced_adj_relation
                    if slot not in relation_order:
                        relation_order.append(slot)
                    # Compared with the Annotator's version: a disputed slot was
                    # set aside above, so `current` is always None here and a
                    # change of label or property went unrecorded.
                    before = current if current is not None else original
                    if (
                        MultiAgentAnnotator._relation_key(before)
                        != MultiAgentAnnotator._relation_key(synced_adj_relation)
                    ):
                        audit["allowed_changes"].append(
                            f'relation "{synced_adj_relation.describe()}" changed '
                            "(final Critic disagreement)"
                        )
                    continue

                if (
                    current is not None
                    and MultiAgentAnnotator._relation_key(current)
                    != MultiAgentAnnotator._relation_key(synced_adj_relation)
                ):
                    audit["rejected_changes"].append(
                        f'relation "{synced_adj_relation.describe()}" changed '
                        "(not in final Critic disagreements)"
                    )
                continue

            # Allow relations produced from span-splitting: both endpoints must be
            # valid final entities and at least one must come from critic missing_annotations.
            split_span_relation = (
                slot[0] in final_type_by_key
                and slot[1] in final_type_by_key
                and (slot[0][0] in missing_by_text or slot[1][0] in missing_by_text)
            )
            if any(
                MultiAgentAnnotator._disagreement_matches_relation(d, synced_adj_relation)
                for d in critic.disagreements
            ):
                final_relations_by_slot[slot] = synced_adj_relation
                relation_order.append(slot)
                audit["allowed_changes"].append(
                    f'relation "{synced_adj_relation.describe()}" added '
                    "(final Critic disagreement)"
                )
            elif split_span_relation:
                final_relations_by_slot[slot] = synced_adj_relation
                relation_order.append(slot)
                audit["allowed_changes"].append(
                    f'relation "{synced_adj_relation.describe()}" added '
                    "(split-span relation from Critic missing annotations)"
                )
            else:
                audit["rejected_changes"].append(
                    f'relation "{synced_adj_relation.describe()}" added '
                    "(not in final Critic disagreements)"
                )

        for slot in disputed_relation_slots:
            if slot not in final_relations_by_slot:
                removed = annotator_relations_by_slot[slot]
                audit["allowed_changes"].append(
                    f'relation "{removed.describe()}" removed '
                    "(final Critic disagreement)"
                )

        out_entities = [final_entities_by_key[key] for key in entity_order]
        out_relations = [final_relations_by_slot[key] for key in relation_order]
        # Final ids e1..en; each relation pointed at the mentions its slot names.
        out_entities, out_relations = _renumber_ids(
            out_entities, entity_order, out_relations, relation_order)

        # Drop entities whose span is strictly nested inside a longer co-annotated
        # entity, and remove any relation that references a dropped entity.
        out_entities, out_relations = MultiAgentAnnotator._remove_nested_entities(
            out_entities, out_relations, audit
        )

        return ConstrainedAdjudication(
            final_entities=out_entities,
            final_relations=out_relations,
            flagged_for_human_review=human_review_flags,
            status="constrained",
            audit=audit,
        )

    @staticmethod
    def _build_adjudicator_summary(
        sentence: str,
        deliberation_messages: List[Dict[str, Any]],
    ) -> str:
        """
        Build a condensed summary of the Annotator↔Critic deliberation
        for the Adjudicator, including:
        - The final annotation and final review (always present).
        - A per-round dispute trajectory (only for multi-round deliberations)
          showing what was challenged and what changed.
        """
        parse_a = MultiAgentAnnotator._parse_annotator_output
        parse_c = MultiAgentAnnotator._parse_critic_output

        # ── Separate messages by round ────────────────────────
        # Messages alternate: Annotator (round 1), Critic (round 1),
        # Annotator (round 2), Critic (round 2), ...
        annotator_msgs: List[Dict[str, Any]] = []
        critic_msgs: List[Dict[str, Any]] = []
        for m in deliberation_messages:
            if m["agent"] == "Annotator":
                annotator_msgs.append(m)
            elif m["agent"] == "Critic":
                critic_msgs.append(m)

        n_rounds = min(len(annotator_msgs), max(len(critic_msgs), 1))

        # ── Parse all structured outputs ──────────────────────
        annotator_outputs = [parse_a(m["content"]) for m in annotator_msgs]
        critic_outputs = [parse_c(m["content"]) for m in critic_msgs]

        # ── Build dispute trajectory (only if >1 round) ──────
        trajectory_lines: List[str] = []
        if n_rounds > 1:
            for r in range(n_rounds):
                round_lines = [f"### Round {r + 1}"]

                # Annotator summary for this round
                a_out = annotator_outputs[r] if r < len(annotator_outputs) else None
                if a_out:
                    n_ent = len(a_out.entities)
                    n_rel = len(a_out.relations)
                    round_lines.append(
                        f"Annotator proposed {n_ent} entities, {n_rel} relations."
                    )
                    # If round > 0, show what changed from previous round
                    if r > 0:
                        prev = annotator_outputs[r - 1]
                        if prev:
                            changes = _diff_annotator_rounds(prev, a_out)
                            if changes:
                                round_lines.append(f"Changes from round {r}: {changes}")
                            else:
                                round_lines.append("No changes from previous round.")

                # Critic summary for this round
                c_out = critic_outputs[r] if r < len(critic_outputs) else None
                if c_out:
                    n_agree = len(c_out.agreements)
                    n_disagree = len(c_out.disagreements)
                    n_missing = len(c_out.missing_annotations)
                    round_lines.append(
                        f"Critic: {n_agree} agreements, "
                        f"{n_disagree} disagreements, "
                        f"{n_missing} missing annotations."
                    )
                    # List each disagreement concisely
                    for d in c_out.disagreements:
                        sev = f" [{d.severity}]" if d.severity else ""
                        ref = f" (guideline: {d.guideline_reference})" if d.guideline_reference else ""
                        round_lines.append(
                            f"  - {d.target}: "
                            f"{d.annotator_label} → {d.proposed_label}{sev}{ref}"
                        )
                    for miss in c_out.missing_annotations:
                        round_lines.append(
                            f"  - MISSING: \"{miss.text}\" → {miss.entity_type}"
                        )

                trajectory_lines.append("\n".join(round_lines))

        # ── Build final-state sections ────────────────────────
        last_annotator_content = annotator_msgs[-1]["content"] if annotator_msgs else "(none)"
        last_critic_content = critic_msgs[-1]["content"] if critic_msgs else "(none)"

        # ── Assemble the full summary ─────────────────────────
        parts = [f'Sentence: "{sentence}"']

        if trajectory_lines:
            parts.append(
                "## Dispute trajectory\n" + "\n\n".join(trajectory_lines)
            )

        parts.append(f"## Final annotation (Annotator)\n{last_annotator_content}")
        parts.append(f"## Final review (Critic)\n{last_critic_content}")
        parts.append("Produce the final annotation.")

        return "\n\n".join(parts)

    @staticmethod
    def _append_jsonl(record: DeliberationRecord, path: Path):
        with path.open("a", encoding="utf8") as f:
            f.write(record.model_dump_json() + "\n")


# ─────────────────────────────────────────────────────────────
# Analysis  (same as vanilla)
# ─────────────────────────────────────────────────────────────

def analyze_disagreements(records: List[DeliberationRecord]) -> Dict[str, Any]:
    stats = {
        "total_sentences": len(records),
        "avg_agreement": 0.0,
        "avg_rounds": 0.0,
        "disagreement_patterns": {},
        "flagged_for_review": [],
        "entity_type_distribution": {},
        "relation_distribution": {},
        "precedents": {
            "total_applied": sum(len(r.precedents_applied) for r in records),
            "total_added": sum(len(r.precedents_added) for r in records),
            "per_sentence_applied": [
                {"sentence": r.sentence[:60], "applied": r.precedents_applied}
                for r in records if r.precedents_applied
            ],
        },
    }
    scores, rounds = [], []
    for rec in records:
        scores.append(rec.agreement_score or 0)
        rounds.append(rec.rounds_used)
        for ent in rec.final_entities:
            stats["entity_type_distribution"][ent.entity_type] = (
                stats["entity_type_distribution"].get(ent.entity_type, 0) + 1
            )
        for rel in rec.final_relations:
            stats["relation_distribution"][rel.relation] = (
                stats["relation_distribution"].get(rel.relation, 0) + 1
            )
        for flag in rec.flagged_for_human_review:
            stats["flagged_for_review"].append(
                {"sentence": rec.sentence, "flag": flag}
            )
    stats["avg_agreement"] = sum(scores) / len(scores) if scores else 0
    stats["avg_rounds"] = sum(rounds) / len(rounds) if rounds else 0
    return stats


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="AG2-based multi-agent annotation for biodiversity IE."
    )
    parser.add_argument("--sentences", type=str, nargs="+")
    parser.add_argument("--input-jsonl", type=Path, default=None)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--guideline", type=Path, default=None)
    parser.add_argument("--seeds", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--annotator-model", type=str, default="qwen3-32B-vllm")
    parser.add_argument("--critic-model", type=str, default="qwen3-32B-vllm")
    parser.add_argument("--adjudicator-model", type=str, default="qwen3-32B-vllm")
    parser.add_argument("--max-rounds", type=int, default=1)
    parser.add_argument(
        "--guideline-search-backend",
        choices=["lexical", "embedding"],
        default="embeding",
        help="Optional guideline_search backend. Defaults to GUIDELINE_SEARCH_BACKEND or lexical.",
    )
    parser.add_argument(
        "--guideline-search-embedding-model",
        type=str,
        default=None,
        help="SentenceTransformer model name used when --guideline-search-backend=embedding.",
    )
    parser.add_argument(
        "--precedent-store",
        type=Path,
        default=None,
        help=(
            "Path to a JSON file for the persistent precedent store. "
            "Loaded on startup if it exists; updated after every sentence. "
            "Omit to use a fresh in-memory store that is discarded after the run."
        ),
    )
    parser.add_argument(
        "--use-dependency-relation-hints", action="store_true",
        help="Enable the dependency-parser relation-candidate net (Option A): surface "
             "syntactically-connected entity pairs that have no relation to the Critic as "
             "candidates to check. Optional recall aid; off by default. Most effective with "
             "--max-rounds >= 2 (so the Annotator can add flagged relations). Also toggle via "
             "DEPENDENCY_RELATION_HINTS=1.",
    )
    parser.add_argument(
        "--dependency-model", type=str, default="en_core_web_trf",
        help="spaCy model for the relation-candidate net (default: en_core_web_trf; "
             "falls back to en_core_web_sm).",
    )
    parser.add_argument(
        "--dependency-max-dep-distance", type=int, default=4,
        help="Max shortest-dependency-path length between two entity heads for a candidate "
             "pair (default: 4). Lower = fewer, tighter candidates.",
    )
    parser.add_argument(
        "--dependency-max-candidates", type=int, default=12,
        help="Max candidate pairs surfaced to the Critic per sentence (default: 12).",
    )

    args = parser.parse_args()

    # Collect sentences
    sentences = []
    if args.sentences:
        sentences = args.sentences
    elif args.input_jsonl:
        with args.input_jsonl.open("r", encoding="utf8") as f:
            for line in f:
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    sentences.append(obj.get("text") or obj.get("sentence", ""))
    else:
        parser.error("Provide --sentences or --input-jsonl")

    # Clear output file
    args.output.write_text("")

    annotator = MultiAgentAnnotator(
        annotator_model=args.annotator_model,
        critic_model=args.critic_model,
        adjudicator_model=args.adjudicator_model,
        schema_path=args.schema,
        guideline_path=args.guideline,
        seeds_path=args.seeds,
        max_rounds=args.max_rounds,
        guideline_search_backend=args.guideline_search_backend,
        guideline_search_embedding_model=args.guideline_search_embedding_model,
        precedent_store_path=args.precedent_store,
        use_dependency_relation_hints=args.use_dependency_relation_hints,
        dependency_model=args.dependency_model,
        dependency_max_dep_distance=args.dependency_max_dep_distance,
        dependency_max_candidates=args.dependency_max_candidates,
    )

    records = annotator.annotate_batch(sentences, output_path=args.output)

    stats = analyze_disagreements(records)
    print(f"\n{'='*60}")
    print(f"  BATCH ANALYSIS")
    print(f"{'='*60}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


