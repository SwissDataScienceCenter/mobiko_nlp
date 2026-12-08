"""
relation_annotation_page.py
----------------------------
Drop-in relation annotation page for the BioNER Streamlit tool.

Integration into streamlit_app_annotate.py
-------------------------------------------
1. Import at the top:
       from relation_annotation_page import render_relation_page

2. Wrap the existing app body in a mode selector.  After
   `st.set_page_config(...)` and the file-upload block, add:

       mode = st.sidebar.radio("Annotation mode", ["NER", "Relations"],
                               horizontal=True)
       if mode == "Relations":
           render_relation_page(model)   # pass the loaded model dict
           st.stop()
       # ... existing NER rendering continues below ...

   `model` is the dict already built by `_load_sets()` in the NER page
   (keyed by (doc_id, sent_idx), values are lists of sentence dicts).
   If you call _load_sets() before the mode branch both pages share the
   same uploaded file and save directory.

Optional per-sentence input keys
--------------------------------
Both are produced by prep scripts and simply absent from older files:

  "relation_hints"  Mark's preliminary "RELATION:<label>" phrases, drawn as a
                    dotted underline (scripts/prepare_relation_annotation_input.py).
  "coref"           Coreference glosses, drawn as "It [mountain range] …" after
                    the mention (scripts/add_coref_annotations.py). Display-only:
                    the gloss is injected between HTML fragments at render time,
                    so `text` and every start_char/end_char stay exactly as
                    uploaded, and nothing about it reaches the export.
  "guideline_hints" Guideline rules shown next to a span (the randomized hint
                    experiment; scripts/hints/assign_hints.py). Each is
                    {"hint_id", "start_char", "end_char", "text", "rule_id",
                    "rule_title", "rule_text"}: the span gets an amber outline
                    and a note marker (an exclamation mark in an amber
                    circle), and the rule is printed under the
                    sentence. Display-only; the export records only which
                    hint_ids were on screen.

Environment
-----------
  MOBIKO_SAVE_DIR   where autosaves go (default /mydata/mobiko/anisia/data/aug_runs).
  MOBIKO_INPUT_DIR  a folder of *.json input files offered in a dropdown, the
                    annotator's own (named after their username) preselected;
                    without it, or when empty, the page falls back to an upload.

URL parameters: ?mode=triplets picks the page, ?user=<name> the annotator.
Keyboard: Alt+P / Alt+N previous / next sentence, Alt+Enter confirm & next.

Optional per-document input key
-------------------------------
  "position"        Integer. When EVERY document in the file has one, the page
                    shows documents in that order instead of sorted by doc_id
                    (per-annotator document order for the hint experiment).
                    Sentence order inside a document never changes.
"""

from __future__ import annotations

import contextlib
import copy
import html as html_mod
import io
import json
import os
import re as re_mod
import tempfile
import datetime
import hashlib
import uuid
from collections import defaultdict
from typing import Dict, List, Tuple

import streamlit as st

# ------------------------------------------------------------------ #
#  Constants                                                          #
# ------------------------------------------------------------------ #

# The relation vocabulary, mirroring src/multi_agent_annotation/Relation schema.csv
# — the same set the pipeline checks relation labels against, so
# what a model can emit is what an annotator can pick.
#
# Inlined rather than read from that CSV because the deployment copies only this
# file and streamlit_app_annotate.py into the image (see deploy_annotate/Dockerfile);
# a runtime read would work in a checkout and return nothing in the container.
# _RELATION_TYPES_FROM_GUIDE below reads the CSV when it IS reachable, and
# deploy_annotate/tests/test_relation_types_match_guide.py fails if the two drift.
RELATION_TYPES = [
    "HAS_PROPERTY",
    "HAS_PROCESS",
    "HAS_ROLE",
    "HAS_VALUE",

    "SUBSET_OF",
    "PART_OF",
    "LOCATED_IN",
    "OCCURS_DURING",

    "HAS_ORIGIN",
    "HAS_DESTINATION",
    "HAS_START",
    "HAS_END",
    
    "USES",
    "REPLACES",
    "INDICATES",

    "ASSOCIATED_WITH",
    "CORRELATES_WITH",
    "INCREASES_WITH",
    "DECREASES_WITH",

    "GREATER_THAN",
    "LESS_THAN",
    "SIMILAR_TO",
    "SAME_AS",
    "DIFFERS_FROM",

    "PARTICIPATES_IN",
    "INTERACTS_WITH",
    "CAUSES",
    "AFFECTS",
    "ENABLES",
    "OBJECT_OF"
]


#  Optional qualifier on a relation itself (not on its arguments), e.g. the
#  sentence states that the relation does NOT hold.  Free additions are kept
#  for the rest of the session, like custom relation types.
RELATION_PROPERTIES = [
    "Negation",
    "Negative_polarity",
    "Exclusive",
    "Dominance",
]

RE_SAVE_DIR = os.environ.get("MOBIKO_SAVE_DIR", "/mydata/mobiko/anisia/data/aug_runs")
RE_MAX_SNAPSHOTS = 50

# Annotation input files kept on the server. When this folder holds *.json
# files the page offers them in a dropdown (the one named after the annotator
# preselected), so nobody has to keep their file at hand; the uploader stays
# available under it as a fallback.
RE_INPUT_DIR = os.environ.get("MOBIKO_INPUT_DIR", "/mydata/mobiko/anisia/data/annotation_input")

# Keyboard shortcuts (Streamlit's own button shortcuts). Alt+letter rather than
# Alt+arrow: Alt+Left/Right is "back"/"forward" in Chrome and Firefox.
SHORTCUT_PREV = "Alt+P"
SHORTCUT_NEXT = "Alt+N"
SHORTCUT_CONFIRM_NEXT = "Alt+Enter"

_CUSTOM_TYPE_SENTINEL = "＋ Custom entity type…"
_CUSTOM_PROPERTY_SENTINEL = "＋ Custom property…"
_NO_PROPERTY = "(none)"

# One background colour per entity type family.
# Chosen to be distinct but soft; same palette as the NER mockup.
_TYPE_COLORS: Dict[str, Tuple[str, str]] = {
    # (background, text-on-background)
    "BIOTIC_ENTITY":              ("#a5d6a7", "#1b5e20"),
    "BIOTIC_PROCESS":             ("#b2dfdb", "#004d40"),
    "BIOTIC_PROPERTY":            ("#80cbc4", "#003d33"),
    "ABIOTIC_ENTITY":             ("#b2ebf2", "#006064"),
    "ABIOTIC_PROCESS":            ("#b3e5fc", "#01579b"),
    "ABIOTIC_PROPERTY":           ("#81d4fa", "#014e89"),
    "SPATIAL_ENTITY":             ("#ffe0b2", "#bf360c"),
    "SPATIAL_PROPERTY":           ("#ffcc80", "#a33000"),
    "TEMPORAL_ENTITY":            ("#e1bee7", "#4a148c"),
    "TEMPORAL_PROPERTY":          ("#ce93d8", "#38006b"),
    "ANTHROPOGENIC_ENTITY":       ("#f8bbd0", "#880e4f"),
    "ANTHROPOGENIC_PROCESS":      ("#f48fb1", "#6d0f40"),
    "ANTHROPOGENIC_PROPERTY":     ("#f06292", "#560a30"),
    "QUALITATIVE_PROPERTY":       ("#f8bbd0", "#880e4f"),
    "QUANTITATIVE_PROPERTY":      ("#b2ebf2", "#006064"),
    "CONCEPT":                    ("#c8e6c9", "#1b5e20"),
}
_DEFAULT_COLOR = ("#e0e0e0", "#333333")


def _canon_known_type(entity_type):
    """A schema type in today's spelling. Files saved before 2026-11-13 write
    "BIOTIC ENTITY"; it is read as "BIOTIC_ENTITY". Anything that is not one of
    the schema types (a custom type) is returned unchanged."""
    if not isinstance(entity_type, str):
        return entity_type
    u = re_mod.sub(r"[\s_]+", "_", entity_type.strip()).upper()
    return u if u in _TYPE_COLORS else entity_type


def _span_color(entity_type: str) -> Tuple[str, str]:
    return _TYPE_COLORS.get(_canon_known_type(entity_type), _DEFAULT_COLOR)


# ------------------------------------------------------------------ #
#  UID helpers                                                        #
# ------------------------------------------------------------------ #

def _uid() -> str:
    return uuid.uuid4().hex[:10]


# ------------------------------------------------------------------ #
#  HTML rendering                                                     #
# ------------------------------------------------------------------ #

def _hint_ranges(g: Dict) -> List[Tuple[int, int]]:
    """Where a guideline hint is outlined: its "outline" ranges when the file
    gives them (the pre-annotated spans the hint overlaps), else its own
    start_char/end_char. Ranges with missing or negative offsets are skipped."""
    raw = g.get("outline") or [[g.get("start_char"), g.get("end_char")]]
    out = []
    for r in raw:
        try:
            a, b = int(r[0]), int(r[1])
        except (TypeError, ValueError, IndexError):
            continue
        if 0 <= a < b:
            out.append((a, b))
    return out


def _note_anchor(g: Dict) -> str:
    """HTML id of the guideline note a hint is shown in. Notes are grouped by
    (rule_id, rule_text), so every span sharing a note links to the same one."""
    h = hashlib.sha1(f'{g.get("rule_id", "")}\n{g.get("rule_text", "")}'
                     .encode("utf-8")).hexdigest()[:10]
    return f"gnote-{h}"


# Click on a span -> the box that edits it; click on a note icon -> its
# guideline note; click on an edge or node of the graph -> the triplet's row or
# the entity's editor. All are plain "#id" links, which already work while the
# box that holds the target is open. This script (installed once on the page from an
# invisible component) makes them reliable when it is closed: it opens every
# closed box on the way up (a click on each header, outermost first, so Streamlit
# records the state), waits for the target to be visible, scrolls to it and
# flashes it, also on a second click on the same span. Without it the plain
# links still work.
_GNOTE_JS = """
<script>
(function () {
  let W, D;
  try { W = window.parent; D = W.document; } catch (e) { return; }
  if (!D || W.__reGnoteClick) return;
  W.__reGnoteClick = true;
  D.addEventListener("click", function (ev) {
    const a = ev.target && ev.target.closest && ev.target.closest("a");
    if (!a) return;
    // HTML links carry href; the links Graphviz puts in its SVG carry xlink:href.
    const href = a.getAttribute("href")
      || a.getAttributeNS("http://www.w3.org/1999/xlink", "href") || "";
    if (!/^#(gnote|eedit|tedit|trip)-/.test(href)) return;
    ev.preventDefault();
    ev.stopPropagation();
    const id = href.slice(1);
    let opened = false;
    (function go(tries) {
      const t = D.getElementById(id);
      if (!t) return;
      // every closed box between the target and the page, outermost first
      const closed = [];
      for (let d = t.closest("details"); d;
           d = d.parentElement && d.parentElement.closest("details")) {
        if (!d.open) closed.unshift(d);
      }
      if (closed.length || t.getBoundingClientRect().width === 0) {
        if (closed.length) { opened = true; closed[0].querySelector("summary").click(); }
        if (tries > 0) setTimeout(function () { go(tries - 1); }, 100);
        return;
      }
      t.scrollIntoView({behavior: "smooth", block: "start"});
      // Opening a box can rerun the page, which may move the target after the
      // first scroll: settle on it once more.
      if (opened) setTimeout(function () {
        const u = D.getElementById(id);
        if (u) u.scrollIntoView({behavior: "smooth", block: "start"});
      }, 700);
      t.classList.remove("re-gnote-flash");
      void t.offsetWidth;
      t.classList.add("re-gnote-flash");
    })(40);
  }, true);
})();
</script>
"""

# The guideline-note marker: an exclamation mark in an amber circle, the same
# amber as the outline on the hinted words. Inline CSS, so it draws the same in
# the sentence (st.html) and in the badges (st.markdown).
def _note_icon_html(size: str = "1.7em") -> str:
    """`size` is the circle's diameter in em of the marker's own 0.8em font:
    the default is ~22px in the sentence, a comfortable click target that
    still sits inside the line."""
    return (
        f'<span style="display:inline-block;width:{size};height:{size};'
        f'border-radius:50%;background:#f9a825;color:#fff;font-size:0.8em;'
        f'line-height:{size};text-align:center;font-weight:700;'
        f'font-family:ui-sans-serif,Arial,sans-serif;vertical-align:middle">!</span>'
    )


_NOTE_ICON_HTML = _note_icon_html()

# Page-wide styles for the things the links above land on.
_PAGE_CSS = """
<style>
.re-gnote,.re-trip{scroll-margin-top:5rem;border-radius:4px;padding:2px 4px}
.re-gnote:target,.re-trip:target{animation:re-gnote-flash 2s ease-out}
.re-gnote.re-gnote-flash,.re-trip.re-gnote-flash{animation:re-gnote-flash2 2s ease-out}
.re-eedit{scroll-margin-top:5rem}
@keyframes re-gnote-flash{from{background:#ffe082}to{background:transparent}}
@keyframes re-gnote-flash2{from{background:#ffe082}to{background:transparent}}
</style>
"""


def _triplet_edit_anchors(rels: List[Dict]) -> Dict[str, str]:
    """Entity uid -> the html id of the triplet box that edits it: the first
    triplet that has the entity as a direct argument and draws editors (a
    hyper-relation draws none). Entities missing from the result can only be
    edited in the Entities block."""
    out: Dict[str, str] = {}
    for rel in rels:
        if _is_hyper(rel) or not rel.get("uid"):
            continue
        for side in ("e1", "e2"):
            kind, uid = _endpoint_ref(rel, side)
            if kind == ENTITY_KIND and uid and uid not in out:
                out[uid] = f"tedit-{rel['uid']}-{side}"
    return out


def _build_entity_html(text: str, spans: List[Dict], hints: List[Dict] | None = None,
                       coref: List[Dict] | None = None,
                       guide_hints: List[Dict] | None = None,
                       edit_anchors: Dict[str, str] | None = None) -> str:
    """
    Return an HTML string with all spans highlighted in their type colour.
    Overlapping spans: inner-most wins (last boundary wins in tie).
    Mark's relation hints (if given) are underlined on top of that.
    Spans/hints with missing char offsets are skipped rather than crashing,
    as are virtual spans (offsets < 0), which have no place in the sentence.

    `coref` are the precomputed coreference glosses (see
    scripts/add_coref_annotations.py): each mention gets a dashed underline and
    its antecedent is rendered right after it as "It [mountain range]". The
    gloss is inserted between fragments at render time and is never part of
    `text`, so every start_char/end_char in the sentence keeps pointing at the
    same character it did in the uploaded file.

    `guide_hints` are guideline-rule hints (the "guideline_hints" key): each
    hinted span gets an amber outline and a small note icon after it that links
    to the rule, which `_render_guideline_hints` prints under the sentence.

    Every entity is a link to the box that edits it, so a click on a span in
    the sentence opens it: `edit_anchors` (from _triplet_edit_anchors) sends an
    entity to its triplet's box, anything else goes to its own editor in the
    Entities block ("#eedit-<uid>").
    """
    n = len(text)
    # Build a character-level label array (entity type or None), and which
    # entity (uid) owns each character, for the edit links.
    labels: List[str | None] = [None] * n
    uid_labels: List[str] = [""] * n
    valid_spans = [
        sp for sp in spans
        if sp.get("start_char") is not None and sp.get("end_char") is not None
        and int(sp["start_char"]) >= 0 and int(sp["end_char"]) >= 0
    ]
    # Sort by span length descending so wider spans paint first and
    # narrower (more specific) spans overwrite them
    for sp in sorted(valid_spans, key=lambda s: s["end_char"] - s["start_char"], reverse=True):
        a = max(0, int(sp["start_char"]))
        b = min(n, int(sp["end_char"]))
        for i in range(a, b):
            labels[i] = sp.get("type", "")
            uid_labels[i] = str(sp.get("uid") or "")

    hint_labels: List[str | None] = [None] * n
    for h in (hints or []):
        if h.get("start_char") is None or h.get("end_char") is None:
            continue
        if int(h["start_char"]) < 0 or int(h["end_char"]) < 0:
            continue
        a = max(0, int(h["start_char"]))
        b = min(n, int(h["end_char"]))
        for i in range(a, b):
            hint_labels[i] = h.get("label", "")

    # Coref mentions are numbered rather than labelled by antecedent, so two
    # different mentions sitting next to each other still break the fragment
    # run (and so a repeated antecedent does not merge two mentions into one).
    coref_labels: List[int | None] = [None] * n
    gloss_by_end: Dict[int, List[Dict]] = {}
    for ci, c in enumerate(coref or []):
        if c.get("start_char") is None or c.get("end_char") is None:
            continue
        if int(c["start_char"]) < 0 or int(c["end_char"]) < 0:
            continue
        if not (c.get("antecedent") or "").strip():
            continue
        a = max(0, int(c["start_char"]))
        b = min(n, int(c["end_char"]))
        if a >= b:
            continue
        for i in range(a, b):
            coref_labels[i] = ci + 1
        gloss_by_end.setdefault(b, []).append(c)

    # Guideline hints: numbered like coref, so two adjacent hinted spans stay
    # two outlines. Overlapping hints: the later one wins the overlap.
    guide_labels: List[int | None] = [None] * n
    guide_titles: Dict[int, str] = {}
    guide_anchors: Dict[int, str] = {}
    for gi, g in enumerate(guide_hints or []):
        ranges = _hint_ranges(g)
        if not ranges:
            continue
        for a, b in ranges:
            for i in range(max(0, a), min(n, b)):
                guide_labels[i] = gi + 1
        guide_titles[gi + 1] = g.get("rule_title", "")
        guide_anchors[gi + 1] = _note_anchor(g)

    # Build fragments: consecutive chars with the same (label, entity, hint,
    # coref, guideline hint) tuple. The entity is part of it so two adjacent
    # entities of the same type stay two chips.
    fragments: List[Tuple[str, str | None, str | None, int | None, int | None,
                          int, str]] = []
    i = 0
    while i < n:
        lab = labels[i]
        ulab = uid_labels[i]
        hlab = hint_labels[i]
        clab = coref_labels[i]
        glab = guide_labels[i]
        j = i + 1
        while (j < n and labels[j] == lab and uid_labels[j] == ulab
               and hint_labels[j] == hlab
               and coref_labels[j] == clab and guide_labels[j] == glab):
            j += 1
        fragments.append((text[i:j], lab, hlab, clab, glab, j, ulab))
        i = j

    # The note icon goes after the last fragment of each hint, so a hint that
    # outlines two words with a gap between them gets one icon, not two.
    last_frag_of_hint: Dict[int, int] = {}
    for k, fr in enumerate(fragments):
        if fr[4] is not None:
            last_frag_of_hint[fr[4]] = k

    parts = []
    for k, (seg, lab, hlab, clab, glab, end, ulab) in enumerate(fragments):
        esc = html_mod.escape(seg)
        styles = []
        titles = []
        if lab is not None:
            bg, fg = _span_color(lab)
            styles.append(f"background:{bg};color:{fg};border-radius:4px;padding:1px 4px;")
            titles.append(lab + (" — click to edit this entity" if ulab else ""))
        if hlab is not None:
            styles.append("border-bottom:3px dotted #d84315;")
            titles.append(f"Mark's relation hint: {hlab}")
        if clab is not None:
            styles.append("text-decoration:underline;text-decoration-style:dashed;"
                          "text-decoration-color:#5b6a8a;text-underline-offset:3px;")
            titles.append("Coreference mention — the bracket after it is the "
                          "resolved referent")
        if glab is not None:
            styles.append("outline:2px solid #f9a825;outline-offset:1px;")
            titles.append(f"Guideline note: {guide_titles.get(glab, '')}")
        if styles:
            mark = (f'<mark style="{"".join(styles)}" '
                    f'title="{html_mod.escape(" / ".join(titles))}">{esc}</mark>')
            if lab is not None and ulab:
                # A plain anchor link: no rerun. The script installed by
                # _render_sentence opens the editor box it points at.
                target = (edit_anchors or {}).get(ulab) or f"eedit-{ulab}"
                mark = f'<a class="re-ent-link" href="#{target}">{mark}</a>'
            piece = mark
        else:
            piece = esc
        if glab is not None and last_frag_of_hint.get(glab) == k:
            tip = f"Go to the guideline note: {guide_titles.get(glab, '')}"
            icon = (f'<a class="re-gnote-link" href="#{guide_anchors[glab]}" '
                    f'title="{html_mod.escape(tip)}">{_NOTE_ICON_HTML}</a>')
            # Kept on the line of the words it follows: a no-wrap wrapper,
            # since browsers break before an inline-block whatever joiner
            # precedes it. Skipped for a long fragment, which must stay free
            # to wrap.
            if len(seg) <= 30:
                piece = f'<span style="white-space:nowrap">{piece}{icon}</span>'
            else:
                piece += icon
        parts.append(piece)
        # The gloss goes after the mention's last character, at a fragment
        # boundary that the coref label itself just created.
        for c in gloss_by_end.get(end, []):
            ante = c.get("antecedent", "")
            conf = (c.get("confidence") or "").lower()
            tip = f"Automatic coreference gloss ({conf or 'unrated'} confidence) — " \
                  f"not part of the sentence"
            parts.append(
                f'<span class="re-coref-gloss" data-conf="{html_mod.escape(conf)}" '
                f'title="{html_mod.escape(tip)}">[{html_mod.escape(ante)}]</span>'
            )

    css = """
    <style>
      .re-sent {
        white-space: pre-wrap;
        word-break: break-word;
        font-family: ui-sans-serif, -apple-system, Segoe UI, Roboto, Arial;
        font-size: 14px;
        line-height: 2;
        background: #f7f9ff;
        border: 1px solid #dbe1ff;
        border-radius: 10px;
        padding: 10px 14px;
        color: #0c1222;
      }
      /* Entity spans set their own background inline; without this a <mark>
         carrying only an underline (a relation hint or a coref mention) would
         pick up the browser's default yellow highlight. */
      mark { cursor: default; background: transparent; }
      a.re-ent-link, a.re-ent-link:hover { color: inherit; text-decoration: none; }
      a.re-ent-link mark { cursor: pointer; }
      a.re-ent-link:hover mark { filter: brightness(0.93); }
      /* The note marker: big enough to hit, with padding that widens the
         target beyond the circle itself. */
      a.re-gnote-link, a.re-gnote-link:hover {
        text-decoration: none; cursor: pointer; font-size: 1em;
        padding: 4px 3px; margin: 0 2px 0 1px;   /* inline: padding widens the
                                                   hit box without moving text */
      }
      a.re-gnote-link:hover span { background: #f57f17; transform: scale(1.1); }
      .re-coref-gloss {
        font-size: 0.82em;
        color: #4a5878;
        background: #eef1fb;
        border: 1px dashed #b9c4e8;
        border-radius: 4px;
        padding: 0 3px;
        margin: 0 2px 0 3px;
        cursor: help;
        vertical-align: baseline;
      }
      .re-coref-gloss[data-conf="low"] { opacity: .72; border-style: dotted; }
    </style>
    """
    return css + f'<div class="re-sent">{"".join(parts)}</div>'


# ------------------------------------------------------------------ #
#  Session-state helpers                                              #
# ------------------------------------------------------------------ #
#  Save / autosave utilities (mirrors NER page behaviour)             #
# ------------------------------------------------------------------ #

def _atomic_write_re(text: str, dst_path: str):
    """Write atomically: temp file → fsync → rename."""
    dirpath = os.path.dirname(dst_path)
    fd, tmppath = tempfile.mkstemp(prefix=".tmp_re_", dir=dirpath, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmppath, dst_path)
        dir_fd = os.open(dirpath, os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if os.path.exists(tmppath):
            try:
                os.remove(tmppath)
            except Exception:
                pass


def _safe_dirname_re(name: str) -> str:
    base = os.path.basename(name)
    stem = os.path.splitext(base)[0]
    safe = re_mod.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return safe or "re_upload"


def _normalize_relation_property(text: str) -> str:
    """Normalize a free-typed relation property to the Mixed_Case convention of
    RELATION_PROPERTIES, e.g. "negative polarity" -> "negative_polarity".
    Unlike relation labels the annotator's capitalisation is kept, so
    "Negative_polarity" survives unchanged. Returns "" if nothing usable
    remains."""
    return re_mod.sub(r"[^A-Za-z0-9]+", "_", text.strip()).strip("_")


def _relation_property_options(*extra: str) -> List[str]:
    """Fixed properties first, then any typed by the annotator this session,
    then whatever `extra` needs to be selectable (the value currently stored on
    the relation being edited)."""
    options = list(RELATION_PROPERTIES)
    seen = st.session_state.get("re_custom_relation_props", [])
    for p in list(seen) + [e for e in extra if e]:
        if p and p not in options:
            options.append(p)
    return options


def _remember_relation_property(p: str):
    if not p or p in RELATION_PROPERTIES:
        return
    seen = st.session_state.setdefault("re_custom_relation_props", [])
    if p not in seen:
        seen.append(p)


def _prune_re_snapshots(save_dir: str):
    """Cap the number of run snapshots, newest kept. A snapshot no descendant
    has merged yet is never pruned: it is the only copy of that session's work
    (see the run index)."""
    if not save_dir or not os.path.isdir(save_dir):
        return
    merged = _merged_run_ids(save_dir)
    snaps = [f for f in os.listdir(save_dir)
             if f.startswith("re_") and f.endswith(".jsonl")
             and f != "re_latest.jsonl"]
    prunable = [f for f in snaps if _run_id_of(f) in merged]
    keep = max(0, RE_MAX_SNAPSHOTS - (len(snaps) - len(prunable)))
    for f in sorted(prunable, key=lambda n: os.path.getmtime(
            os.path.join(save_dir, n)), reverse=True)[keep:]:
        try:
            os.remove(os.path.join(save_dir, f))
        except Exception:
            pass


def _re_current_paths():
    save_dir = st.session_state.get("re_upload_dir")
    if not save_dir:
        return None, None
    run_id = st.session_state.get("re_run_id", "unknown")
    run_path    = os.path.join(save_dir, f"re_{run_id}.jsonl")
    latest_path = os.path.join(save_dir, "re_latest.jsonl")
    return run_path, latest_path


def _maybe_autosave_re(model, keys, touched: bool = True):
    """Write the snapshot. `touched` marks the sentence on screen as the last
    one annotated; it is False for saves that are bookkeeping rather than an
    edit (consolidating merged sessions), which happen on whatever sentence
    the page opened on."""
    if touched:
        _mark_last_annotated(keys)
    run_path, latest_path = _re_current_paths()
    if not run_path or not latest_path:
        return
    payload = export_relations_jsonl(model, keys)
    _atomic_write_re(payload, run_path)
    _atomic_write_re(payload, latest_path)
    st.session_state["re_saved_at"] = datetime.datetime.now().strftime("%H:%M:%S")
    # Written before pruning: the index is what tells pruning which snapshots
    # are already contained in a newer one and may go.
    _record_run(os.path.dirname(run_path))
    _prune_re_snapshots(os.path.dirname(run_path))


# ------------------------------------------------------------------ #
#  Run index                                                          #
# ------------------------------------------------------------------ #
#  Each session writes a full snapshot, so a snapshot alone cannot say
#  whether an annotation missing from it was deleted or simply never
#  seen by that session.  The index records which runs a run was built
#  from ('parents'), which makes that difference explicit:
#    - a run listed as somebody's ancestor is superseded — its work is
#      already inside the descendant, so it is not merged again and the
#      deletions the descendant made stick;
#    - a run nobody descends from is a head: work that exists nowhere
#      else and has to be merged in.
#  A missing or unreadable index degrades to "every snapshot is a head",
#  i.e. the plain union that scripts/merge_relation_annotations.py does.
# ------------------------------------------------------------------ #

RE_RUNS_INDEX = "re_runs.json"


def _run_id_of(filename: str) -> str:
    m = re_mod.match(r"re_(.+)\.jsonl$", os.path.basename(filename))
    return m.group(1) if m else ""


def _load_runs_index(save_dir: str) -> Dict[str, Dict]:
    path = os.path.join(save_dir or "", RE_RUNS_INDEX)
    if not save_dir or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        runs = data.get("runs", {})
        return runs if isinstance(runs, dict) else {}
    except Exception:
        return {}


def _record_run(save_dir: str):
    """Register the current run and the heads it was merged from."""
    if not save_dir:
        return
    run_id = st.session_state.get("re_run_id")
    if not run_id:
        return
    runs = _load_runs_index(save_dir)
    entry = runs.setdefault(run_id, {})
    entry["parents"] = list(st.session_state.get("re_run_parents", []))
    entry["annotator"] = st.session_state.get("re_username", "")
    entry["saved_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    entry["relations"] = sum(
        len(v) for v in st.session_state.get("rel_gold", {}).values())
    last = st.session_state.get("re_last_key")
    if last is not None:
        entry["last_key"] = list(last)
    try:
        _atomic_write_re(
            json.dumps({"runs": runs}, ensure_ascii=False, indent=1),
            os.path.join(save_dir, RE_RUNS_INDEX),
        )
    except Exception:
        # The index is an optimisation, not the data: losing it costs a
        # redundant merge next time, never an annotation.
        pass


# ------------------------------------------------------------------ #
#  Last annotated sentence                                            #
# ------------------------------------------------------------------ #
#  So an annotator coming back to a file — or one who wandered off with
#  Prev/Next to look at context — can find where they stopped.  Kept in
#  session state while working and in the run index across sessions;
#  a resumed run inherits it until its own first edit replaces it.
# ------------------------------------------------------------------ #

def _mark_last_annotated(keys: List[Tuple]):
    idx = st.session_state.get("re_sentence_idx")
    if isinstance(idx, int) and 0 <= idx < len(keys):
        st.session_state.re_last_key = keys[idx]


def _last_annotated_from_index(save_dir: str, keys: List[Tuple]) -> Optional[Tuple]:
    """The sentence of the most recently saved run that recorded one, if it
    is still in this file. Runs from before this was recorded have none."""
    by_list = {tuple(k): k for k in keys}
    best_at, best = "", None
    for entry in _load_runs_index(save_dir).values():
        last = entry.get("last_key")
        at = str(entry.get("saved_at", ""))
        if isinstance(last, list) and tuple(last) in by_list and at >= best_at:
            best_at, best = at, by_list[tuple(last)]
    return best


def _merged_run_ids(save_dir: str) -> set:
    """Runs that some other run was built from, transitively."""
    runs = _load_runs_index(save_dir)
    merged: set = set()
    frontier = list(runs)
    while frontier:
        for parent in runs.get(frontier.pop(), {}).get("parents", []) or []:
            if parent not in merged:
                merged.add(parent)
                frontier.append(parent)
    return merged


def _re_snapshot_order_key(save_dir: str, name: str) -> Tuple[str, float]:
    """Oldest first. Run ids start with a timestamp; mtime breaks ties between
    two runs started in the same second."""
    stamp = re_mod.match(r"re_(\d{8}-\d{6})-", name)
    try:
        mtime = os.path.getmtime(os.path.join(save_dir, name))
    except OSError:
        mtime = 0.0
    return (stamp.group(1) if stamp else "00000000-000000", mtime)


def _re_unmerged_snapshots(save_dir: str) -> List[Tuple[str, str]]:
    """(run_id, path) of every snapshot whose work is not already inside a
    newer one, oldest first — everything that has to be merged to show all the
    work done on this file so far.

    re_latest.jsonl joins the list only when it matches no run snapshot byte
    for byte, in which case it is the sole copy of a session whose own
    snapshot went missing."""
    if not save_dir or not os.path.isdir(save_dir):
        return []
    merged = _merged_run_ids(save_dir)
    names = [f for f in os.listdir(save_dir)
             if f.startswith("re_") and f.endswith(".jsonl")
             and os.path.isfile(os.path.join(save_dir, f))
             and os.path.getsize(os.path.join(save_dir, f)) > 0]
    runs = sorted((f for f in names if f != "re_latest.jsonl"),
                  key=lambda n: _re_snapshot_order_key(save_dir, n))
    heads = [(_run_id_of(f), os.path.join(save_dir, f))
             for f in runs if _run_id_of(f) not in merged]

    if "re_latest.jsonl" in names:
        latest = os.path.join(save_dir, "re_latest.jsonl")
        try:
            blob = open(latest, "rb").read()
            twin = any(open(os.path.join(save_dir, f), "rb").read() == blob
                       for f in runs)
        except OSError:
            twin = True
        if not twin:
            heads.append(("latest", latest))
    return heads


# ------------------------------------------------------------------ #
#  Resuming an interrupted session                                    #
# ------------------------------------------------------------------ #
#  Session state dies with the browser tab, so re-uploading a file would
#  otherwise start from the file's entities again and lose everything
#  annotated before.  What is on disk is therefore read back whenever the
#  same annotator opens the same file: those entities and relations
#  become the working state, editable exactly as if they had just been
#  annotated.
#
#  Not just the newest file: each session writes a snapshot of its own
#  state, and sessions from before this resuming existed each started
#  empty, so their snapshots hold disjoint parts of the work — several
#  sittings on one file end up in several files, none of them complete.
#  All the sessions that no newer one already contains are therefore
#  merged (see the run index and the merge section below), and the result
#  is saved as this session's snapshot so the consolidation happens once.
#  Nothing is ever deleted or rewritten: every earlier snapshot stays on
#  disk as the record of what was annotated when.
# ------------------------------------------------------------------ #

#  Recomputed on export from the (kind, uid) references, so they are not
#  part of what a relation stores.
_DERIVED_REL_FIELDS = ("text", "level")


def _load_re_saved(path: str) -> Dict[Tuple, Dict]:
    """(doc_id, sent_idx) → saved sentence record, from a file this page wrote.
    Sentences are exported in sent_idx order over the whole document, so their
    position in the list is their index."""
    out: Dict[Tuple, Dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            doc_id = rec.get("doc_id", "unknown")
            for i, sent in enumerate(rec.get("sentences", []) or []):
                out[(doc_id, i)] = sent
    return out


# ------------------------------------------------------------------ #
#  Merging snapshots                                                  #
# ------------------------------------------------------------------ #
#  The same algorithm as scripts/merge_relation_annotations.py, which
#  merges these snapshots offline — keep the two in step.  Entities and
#  relations are unioned by structural signature rather than by uid,
#  because uids are minted per session: the same relation added in two
#  sessions carries two different uids and must still collapse into one.
# ------------------------------------------------------------------ #

def _span_sig(sp: Dict, with_uid: bool = True) -> Tuple:
    """Identity of an entity: offsets, type, text and whether it is virtual.
    Virtualness is derived, not read, so a signature taken from an 'original'
    snapshot (which has no 'virtual' key) still matches.

    The uid is part of it too. One sentence can hold two copies of the same
    span on purpose: "one property mention per bearer" gives "body sizes of
    bees and insectivorous birds" one "body sizes" per bearer, and a
    comparison gives each side its own copy ("evenness" in soils SIMILAR_TO
    "evenness" in ice). Without the uid the copies were one signature, the
    restore merged them into one entity and their triplets collapsed or became
    self-relations. Virtual entities (one implied "elevation" per site, agreed
    on 3 Nov 2026) had the same problem first.

    ``with_uid=False`` gives the uid-less form. An 'original' snapshot (stored
    without a uid) is matched against it, and so is the same entity created
    under different uids in two sessions."""
    start, end = sp.get("start_char"), sp.get("end_char")
    start = None if start is None else int(start)
    end = None if end is None else int(end)
    virtual = (bool(sp.get("virtual")) or start is None or end is None
               or start < 0 or end < 0)
    sig = (start, end, sp.get("type", "") or "", sp.get("text", "") or "", virtual)
    if with_uid and sp.get("uid"):
        sig += (sp["uid"],)
    return sig


def _topo_order(relations: List[Dict]) -> List[Dict]:
    """Arguments before the relations that use them, so a hyper-relation is
    only merged once its argument has a merged uid to point at."""
    by_uid = {r["uid"]: r for r in relations if r.get("uid")}
    ordered: List[Dict] = []
    seen: set = set()

    def visit(rel: Dict, trail: set):
        uid = rel.get("uid")
        if uid in seen or uid in trail:
            return
        trail.add(uid)
        for side in ("e1", "e2"):
            kind, ref = _endpoint_ref(rel, side)
            if kind == RELATION_KIND and ref in by_uid:
                visit(by_uid[ref], trail)
        trail.discard(uid)
        seen.add(uid)
        ordered.append(rel)

    for rel in relations:
        if rel.get("uid"):
            visit(rel, set())
        else:
            ordered.append(rel)      # no uid: nothing can reference it
    return ordered


class _SentenceMerge:
    """One sentence's merged entities and relations, built snapshot by
    snapshot, oldest first."""

    def __init__(self):
        self.spans: List[Dict] = []
        self.span_uid_by_sig: Dict[Tuple, str] = {}
        # uid-less signature → every merged entity with it, in merge order.
        self.span_uids_by_loose: Dict[Tuple, List[str]] = {}
        self.relations: List[Dict] = []
        self.rel_uid_by_sig: Dict[Tuple, str] = {}

    # -- entities ---------------------------------------------------
    def add_spans(self, spans: List[Dict], source: str) -> Dict[str, str]:
        """Union entities by signature. Returns this snapshot's uid → merged
        uid map, so its relations can be repointed at the merged entities."""
        uid_map: Dict[str, str] = {}
        used = {s["uid"] for s in self.spans if s.get("uid")}
        snapshot_uids = {sp["uid"] for sp in spans if sp.get("uid")}
        claimed: set = set()       # merged entities this snapshot already matched
        for sp in spans:
            sig = _span_sig(sp)
            own_uid = sp.get("uid")
            siblings = snapshot_uids - {own_uid}
            if sig not in self.span_uid_by_sig:
                # The same entity under another uid: two sessions each created
                # it. Match it to a merged entity with that content, unless
                # this snapshot has that entity itself (then it is a deliberate
                # second copy) or another of its entities already matched it.
                loose = _span_sig(sp, with_uid=False)
                twin = next((u for u in self.span_uids_by_loose.get(loose, [])
                             if u not in snapshot_uids and u not in claimed),
                            None)
                if twin is not None and self._supersedes(sp, sig, siblings) is None:
                    self.span_uid_by_sig[sig] = twin
            superseded = self._supersedes(sp, sig, siblings)
            if superseded is not None:
                # This session corrected an entity an earlier one had (the page
                # records the pre-edit state in 'original'): the merged entity
                # keeps its uid and takes the corrected content, so relations
                # recorded before the fix follow it automatically.
                merged = next(s for s in self.spans if s["uid"] == superseded)
                merged.update({k: v for k, v in sp.items() if k != "uid"})
                _add_source(merged, source)
                # Both signatures must resolve to it: the old one because
                # earlier relations stored the pre-edit dict.
                self.span_uid_by_sig[sig] = superseded
                self._index_loose(sp, superseded)
                claimed.add(superseded)
                if own_uid:
                    uid_map[own_uid] = superseded
                continue
            if sig in self.span_uid_by_sig:
                merged_uid = self.span_uid_by_sig[sig]
                merged = next(s for s in self.spans if s.get("uid") == merged_uid)
                # A later session may carry a richer version of the same entity
                # (concept_text filled in, edit provenance): fill gaps only,
                # never overwrite what is already there.
                for k, v in sp.items():
                    if k != "uid" and k not in merged:
                        merged[k] = v
                _add_source(merged, source)
                claimed.add(merged_uid)
            else:
                merged = copy.deepcopy(sp)
                merged_uid = own_uid or _uid()
                if merged_uid in used:            # collision across sessions
                    merged_uid = _uid()
                    while merged_uid in used:
                        merged_uid = _uid()
                merged["uid"] = merged_uid
                _add_source(merged, source)
                used.add(merged_uid)
                self.spans.append(merged)
                self.span_uid_by_sig[sig] = merged_uid
                self._index_loose(sp, merged_uid)
                claimed.add(merged_uid)
            if own_uid:
                uid_map[own_uid] = merged_uid
        return uid_map

    def _index_loose(self, sp: Dict, merged_uid: str):
        loose = _span_sig(sp, with_uid=False)
        uids = self.span_uids_by_loose.setdefault(loose, [])
        if merged_uid not in uids:
            uids.append(merged_uid)

    def _supersedes(self, sp: Dict, sig: Tuple,
                    siblings: set = frozenset()) -> str | None:
        """The merged uid this entity is an edit of, or None. ``siblings`` are
        the snapshot's other entities, which it can never be an edit of."""
        if sig in self.span_uid_by_sig:
            return None                          # identical entity, not an edit
        original = sp.get("original")
        if not isinstance(original, dict):
            return None
        # The edited entity keeps its uid, so the original under that uid is
        # the one it edits. Content alone is ambiguous when the sentence holds
        # two copies of the span: it would pick the first copy.
        own_uid = sp.get("uid")
        if own_uid:
            hit = self.span_uid_by_sig.get(_span_sig({**original, "uid": own_uid}))
            if hit:
                return hit
            # The entity is unedited in the merge so far but stored under its
            # own uid with the original's content.
            if own_uid in self.span_uids_by_loose.get(
                    _span_sig(original, with_uid=False), []):
                return own_uid
        # Last resort, for a uid that changed between sessions: content.
        return next((u for u in self.span_uids_by_loose.get(
            _span_sig(original, with_uid=False), []) if u not in siblings), None)

    # -- relations --------------------------------------------------
    def add_relations(self, relations: List[Dict], span_uid_map: Dict[str, str],
                      source: str) -> Tuple[int, int]:
        """Union relations. Returns (added, deduped)."""
        rel_uid_map: Dict[str, str] = {}
        added = deduped = 0

        for rel in _topo_order(relations):
            # Identity is the label plus what both arguments resolve to AFTER
            # the entity merge, not what the snapshot stored: an entity retyped
            # in a later session has a different span signature there, and
            # signing on that would keep one relation twice. Topological order
            # guarantees a hyper-relation's argument already has its merged uid.
            refs: Dict[str, Tuple[str, str]] = {}
            for side in ("e1", "e2"):
                kind, ref = _endpoint_ref(rel, side)
                if kind == RELATION_KIND:
                    # Argument missing from this snapshot: keep the reference
                    # rather than dropping the relation.
                    refs[side] = (RELATION_KIND, rel_uid_map.get(ref, ref))
                else:
                    # Match on the stored span dict first, not on the uid: the
                    # uploaded files reuse one uid for two different entities,
                    # so a uid alone does not say which one is meant.
                    # The stored dict carries its uid, so a sentence's two
                    # copies of one span stay apart. A stored dict without a
                    # uid falls back to the content, after the uid.
                    stored = rel.get(side, {}) or {}
                    by_sig = self.span_uid_by_sig.get(_span_sig(stored))
                    by_content = next(iter(self.span_uids_by_loose.get(
                        _span_sig(stored, with_uid=False), [])), None)
                    refs[side] = (ENTITY_KIND,
                                  by_sig or span_uid_map.get(ref) or by_content
                                  or ref or "")
            sig = (refs["e1"], rel.get("relation", ""), refs["e2"])

            if sig in self.rel_uid_by_sig:
                kept_uid = self.rel_uid_by_sig[sig]
                kept = next(r for r in self.relations if r["uid"] == kept_uid)
                _add_source(kept, source)
                # Never lose annotator text to deduplication.
                note = (rel.get("note") or "").strip()
                if note and note not in (kept.get("note") or ""):
                    kept["note"] = " | ".join(
                        p for p in [(kept.get("note") or "").strip(), note] if p
                    )
                # A property set in a later session wins; one only the older
                # copy has is kept.
                if rel.get("property"):
                    kept["property"] = rel["property"]
                # Doubt raised in either copy is kept.
                if rel.get("uncertain"):
                    kept["uncertain"] = True
                if rel.get("uid"):
                    rel_uid_map[rel["uid"]] = kept_uid
                deduped += 1
                continue

            merged = _relation_from_saved(rel)
            merged_uid = merged["uid"]
            if any(r["uid"] == merged_uid for r in self.relations):
                merged_uid = _uid()
                while any(r["uid"] == merged_uid for r in self.relations):
                    merged_uid = _uid()
                merged["uid"] = merged_uid

            for side in ("e1", "e2"):
                merged[f"{side}_kind"], merged[f"{side}_uid"] = refs[side]
            _add_source(merged, source)
            self.relations.append(merged)
            self.rel_uid_by_sig[sig] = merged_uid
            if rel.get("uid"):
                rel_uid_map[rel["uid"]] = merged_uid
            added += 1
        return added, deduped


def _add_source(item: Dict, source: str):
    """Which run(s) an entity or relation came from — provenance the offline
    merge records too."""
    runs = item.setdefault("source_runs", [])
    if source not in runs:
        runs.append(source)


def _relation_from_saved(rel: Dict) -> Dict:
    """An exported relation stripped back to what the page stores. e1/e2 are
    kept as the fallback snapshot they already were; the live values come from
    resolving e1_uid/e2_uid against the restored entities and relations."""
    out = {k: v for k, v in rel.items() if k not in _DERIVED_REL_FIELDS}
    out.setdefault("uid", _uid())
    out.setdefault("relation", "")
    out.setdefault("property", "")
    out.setdefault("e1_kind", ENTITY_KIND)
    out.setdefault("e2_kind", ENTITY_KIND)
    return out


def _restore_re_progress(model: Dict, keys: List[Tuple],
                         sources: List[Tuple[str, str]]) -> Dict:
    """Merge every given snapshot into the working entity and relation state,
    oldest first, and report what came from where.

    `sources` is [(run_id, path)]. Merging rather than reading only the newest
    file is what makes ALL the work show up: before sessions resumed each
    other, every session's snapshot held only its own relations, so the work of
    several sittings sits in several files.

    Call before _init_rel_state/_init_ent_state, which then only seed the
    sentences nothing was restored for."""
    ent_store = st.session_state.setdefault("ent_gold", {})
    rel_store = st.session_state.setdefault("rel_gold", {})
    merges: Dict[Tuple, _SentenceMerge] = {}
    restored_comments: Dict[Tuple, str] = {}
    restored_flags: Dict[str, Dict[Tuple, bool]] = {f: {} for f in SENTENCE_FLAGS}
    stats = {"sentences": 0, "relations": 0, "added": 0, "edited": 0,
             "skipped": 0, "deduped": 0, "comments": 0, "files": [], "sources": []}

    for run, path in sources:
        try:
            saved = _load_re_saved(path)
        except Exception as exc:
            stats["files"].append({"run": run, "path": path, "error": str(exc)})
            continue
        file_added = file_deduped = 0
        for key in keys:
            rec = saved.get(key)
            if not rec:
                continue
            # Only adopt a record that belongs to this very sentence: a
            # snapshot taken from a different version of the file must not be
            # grafted on top of text it does not address.
            if (rec.get("text") or "") != _get_text(model, key):
                stats["skipped"] += 1
                continue
            merge = merges.setdefault(key, _SentenceMerge())
            # Oldest snapshot first, so the newest non-empty comment wins.
            # Unlike spans and relations a comment is not unioned: two sittings
            # concatenated would read as one garbled note.
            if rec.get("comment"):
                restored_comments[key] = str(rec["comment"])
            # OR, not newest-wins: the heads merged here are sessions that ran
            # side by side (a resumed session supersedes its parents, so
            # those are never merged), and a sentence confirmed in either was
            # confirmed — the same union relations get.
            for flag in SENTENCE_FLAGS:
                restored_flags[flag][key] = (restored_flags[flag].get(key, False)
                                             or bool(rec.get(flag)))
            uid_map = merge.add_spans(rec.get("spans") or [], run)
            added, deduped = merge.add_relations(
                rec.get("relations") or [], uid_map, run)
            file_added += added
            file_deduped += deduped
        stats["files"].append({"run": run, "path": path,
                               "added": file_added, "deduped": file_deduped})
        stats["deduped"] += file_deduped
        if run not in stats["sources"]:
            stats["sources"].append(run)

    for key, merge in merges.items():
        # Wholesale, including an empty list: the merged spans are the
        # annotator's working set, so an entity deleted in every snapshot that
        # saw it must not come back from the uploaded file.
        ent_store[key] = merge.spans
        stats["added"] += sum(1 for sp in merge.spans if sp.get("added_by"))
        stats["edited"] += sum(1 for sp in merge.spans if sp.get("edited_by"))
        for sp in merge.spans:
            _remember_entity_type(sp.get("type", ""))
        # Restored work is the annotator's: an empty relation list here means
        # they rejected every triplet, so the file must not refill it.
        st.session_state.setdefault("re_rel_seeded", set()).add(key)
        rel_store[key] = merge.relations
        if merge.relations:
            stats["relations"] += len(merge.relations)
            stats["sentences"] += 1
            # Properties typed in an earlier session have to be selectable
            # again. Relation labels do not: the dropdown is RELATION_TYPES only.
            for r in merge.relations:
                _remember_relation_property(r.get("property", ""))

    comment_store = st.session_state.setdefault("re_comments", {})
    for key, comment in restored_comments.items():
        comment_store[key] = comment
    stats["comments"] = len(restored_comments)
    for flag in SENTENCE_FLAGS:
        _flag_store(flag).update(restored_flags[flag])
    stats["confirmed"] = sum(restored_flags["confirmed"].values())
    return stats


def _goto_sentence(idx: int):
    """Move to a sentence. The 'Jump to' box is remounted (see its widget key)
    so it shows the sentence actually being displayed."""
    st.session_state.re_sentence_idx = idx
    st.session_state.re_nav_ver = st.session_state.get("re_nav_ver", 0) + 1


def _session_gen() -> int:
    """Bumped every time the (file, annotator) pair changes; part of the
    add-form widget keys so a form half-filled for one pair cannot reappear
    pre-filled for the next."""
    return st.session_state.get("re_session_gen", 0)


def _resume_summary(stats: Dict) -> str:
    bits = [f"{stats['relations']} relation(s) on {stats['sentences']} "
            f"sentence(s)"]
    if stats["added"] or stats["edited"]:
        bits.append(f"{stats['added']} added / {stats['edited']} edited "
                    f"entities")
    n = len(stats["sources"])
    out = ("Continuing your earlier annotation of this file: "
           + ", ".join(bits)
           + (f" merged from {n} earlier session(s)." if n > 1
              else " restored from your last session."))
    if stats["deduped"]:
        out += (f" {stats['deduped']} relation(s) were annotated in more than "
                f"one session and were kept once.")
    if stats["skipped"]:
        out += (f" {stats['skipped']} saved sentence(s) did not match this "
                f"file's text and were left out.")
    return out


def _render_resume_details(stats: Dict):
    """Which snapshot contributed what — the merge is only trustworthy if it
    can be checked against the files on disk."""
    if not stats.get("files"):
        return
    with st.expander(f"Sessions merged ({len(stats['files'])})",
                     expanded=False):
        for entry in stats["files"]:
            if entry.get("error"):
                st.markdown(f"- `{entry['path']}` — **unreadable**: "
                            f"{entry['error']}")
                continue
            detail = f"{entry['added']} relation(s)"
            if entry["deduped"]:
                detail += f", {entry['deduped']} already present"
            st.markdown(f"- `{os.path.basename(entry['path'])}` → {detail}")
        st.caption("Merged oldest first. Identical relations from two sessions "
                   "are kept once; both sessions' notes are preserved. The "
                   "offline equivalent is "
                   "`scripts/merge_relation_annotations.py`.")


# ------------------------------------------------------------------ #
#  JSON loader (RE files are JSON, not JSONL)                         #
# ------------------------------------------------------------------ #

def load_json_grouped(file_buffer) -> Dict:
    """
    Parse a JSON file into the same (doc_id, sent_idx) → [sent_dict] structure
    used throughout the app.  Accepts three shapes:
      - A single record:  {"doc_id": "...", "sentences": [...]}
      - A list of records: [{"doc_id": "...", "sentences": [...]}, ...]
      - A plain list of sentences (no doc_id wrapper): [{"text":..., "spans":...}, ...]
    """
    raw = file_buffer.read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    data = json.loads(raw)

    spans_by_key: Dict = defaultdict(list)

    # Normalise to a list of doc-level records
    if isinstance(data, dict):
        records = [data]
    elif isinstance(data, list):
        # Check whether items are doc records or bare sentences
        if data and isinstance(data[0], dict) and "sentences" in data[0]:
            records = data
        else:
            # Bare sentence list — wrap in a single synthetic record
            records = [{"doc_id": "doc_0", "sentences": data}]
    else:
        raise ValueError(f"Unexpected JSON shape: {type(data)}")

    # Per-annotator document order: honoured only when EVERY document carries
    # an integer "position", so a file that half-uses it cannot reorder silently.
    ordered = bool(records) and all(isinstance(r.get("position"), int) for r in records)
    for rec in records:
        doc_id = rec.get("doc_id", "unknown")
        for i, sent in enumerate(rec.get("sentences", [])):
            if ordered:
                sent["_doc_position"] = rec["position"]
            for sp in sent.get("spans", []) or []:
                if isinstance(sp, dict) and sp.get("type"):
                    sp["type"] = _canon_known_type(sp["type"])
            for rel in sent.get("relations", []) or []:
                if isinstance(rel, dict):
                    for k in ("e1_type", "e2_type"):
                        if rel.get(k):
                            rel[k] = _canon_known_type(rel[k])
            spans_by_key[(doc_id, i)].append(sent)

    return spans_by_key


def _ordered_keys(model: Dict) -> List[Tuple]:
    """Sentence keys in display order: by document "position" when the file
    sets one for every document, else by doc_id; sentence index within a
    document either way. Without positions this is exactly sorted(model)."""
    def pos(k):
        for sent in model.get(k, []):
            if isinstance(sent.get("_doc_position"), int):
                return sent["_doc_position"]
        return 0
    return sorted(model.keys(), key=lambda k: (pos(k), k))


# ------------------------------------------------------------------ #

def _init_rel_state(keys: List[Tuple], model: Optional[Dict] = None,
                    seed_from_file: bool = False):
    """Create the working relation lists.

    With `seed_from_file` (triplet mode) each sentence starts from the model's
    triplets instead of empty. Endpoints are re-pointed at the working entities:
    _init_ent_state re-issues a uid that the file reused, so a relation's
    e1_uid/e2_uid can name a span that no longer exists under that id, and the
    triplet would render with both arguments blank. It must therefore run AFTER
    _init_ent_state.

    Each sentence is seeded at most once per (file, annotator) load, and never
    when its work was restored: this runs on every rerun, and seeding whenever
    the list is empty brought the model's triplets back as soon as an annotator
    deleted the last one — including on reload of a confirmed sentence whose
    triplets were all rejected.
    """
    if "rel_gold" not in st.session_state:
        st.session_state.rel_gold = {k: [] for k in keys}
    done = st.session_state.setdefault("re_rel_seeded", set())
    for k in keys:
        st.session_state.rel_gold.setdefault(k, [])
        if k in done:
            continue
        done.add(k)
        if not seed_from_file or model is None or st.session_state.rel_gold[k]:
            continue
        seeded = _seed_relations(model, k)
        if seeded:
            st.session_state.rel_gold[k] = seeded


def _seed_relations(model: Dict, key: Tuple) -> List[Dict]:
    """The file's relations for one sentence, re-pointed at the working spans."""
    file_rels = _get_relations(model, key)
    if not file_rels:
        return []

    spans = _cur_spans(key)
    # A working span is reachable by the uid it now has, by the uid it had in
    # the file when that was re-issued, and by its content signature — which is
    # what the page itself uses as entity identity everywhere else.
    by_uid: Dict[str, Dict] = {}
    by_sig: Dict[Tuple, Dict] = {}
    for sp in spans:
        by_uid[sp["uid"]] = sp
        if sp.get("uid_from_file"):
            by_uid.setdefault(sp["uid_from_file"], sp)
        # Signatures carry the uid, which a re-issued span no longer has:
        # index the uid-less form too.
        by_sig.setdefault(_span_sig(sp), sp)
        by_sig.setdefault(_span_sig(sp, with_uid=False), sp)

    def _resolve(rel: Dict, side: str) -> Optional[Dict]:
        hit = by_uid.get(rel.get(f"{side}_uid"))
        if hit is not None:
            return hit
        embedded = rel.get(side)
        if not isinstance(embedded, dict):
            return None
        return (by_sig.get(_span_sig(embedded))
                or by_sig.get(_span_sig(embedded, with_uid=False)))

    out: List[Dict] = []
    for rel in file_rels:
        if rel.get("e1_kind", ENTITY_KIND) != ENTITY_KIND or \
                rel.get("e2_kind", ENTITY_KIND) != ENTITY_KIND:
            # Hyper-relations reference other triplets, whose uids are minted
            # here rather than read from the file; skip rather than emit a
            # triplet pointing at nothing.
            continue
        e1, e2 = _resolve(rel, "e1"), _resolve(rel, "e2")
        if e1 is None or e2 is None or e1["uid"] == e2["uid"]:
            continue
        seeded = copy.deepcopy(rel)
        seeded["uid"] = rel.get("uid") or _uid()
        seeded["e1_kind"] = seeded["e2_kind"] = ENTITY_KIND
        seeded["e1_uid"], seeded["e2_uid"] = e1["uid"], e2["uid"]
        seeded.setdefault("property", "")
        seeded.setdefault("note", "")
        # Where the triplet came from, so the annotator can tell a model
        # proposal from something they added themselves.
        seeded["from_model"] = True
        out.append(seeded)
    return out


def _get_spans(model: Dict, key: Tuple) -> List[Dict]:
    """Return the spans list for a (doc_id, sent_idx) key."""
    for sent_dict in model.get(key, []):
        spans = sent_dict.get("spans", [])
        if spans:
            return spans
    return []


def _get_hints(model: Dict, key: Tuple) -> List[Dict]:
    """Return Mark's relation_hints list (if any) for a (doc_id, sent_idx) key."""
    for sent_dict in model.get(key, []):
        hints = sent_dict.get("relation_hints", [])
        if hints:
            return hints
    return []


def _get_relations(model: Dict, key: Tuple) -> List[Dict]:
    """Relations carried by the uploaded file itself, for triplet mode.

    Relation mode ignores this key: there, the file supplies entities and the
    annotator draws every triplet, so seeding from the file would put words in
    their mouth. Triplet mode is the opposite job — the triplets are a model's
    proposals and the annotator is reviewing them — so they have to be on screen
    from the start. Written by scripts/agent_jsonl_to_relation_input.py.
    """
    for sent_dict in model.get(key, []):
        rels = sent_dict.get("relations", [])
        if rels:
            return rels
    return []


def _get_comment(model: Dict, key: Tuple) -> str:
    """A per-sentence free-text note carried by the uploaded file, if any.

    Sentence-level rather than relation-level on purpose: the "note" field on a
    relation is about that triplet, and annotators had nowhere to record
    something about the sentence as a whole — that it is ambiguous, off-topic,
    or needs a second opinion."""
    for sent_dict in model.get(key, []):
        comment = sent_dict.get("comment")
        if comment:
            return str(comment)
    return ""


def _cur_comment(key: Tuple) -> str:
    return st.session_state.get("re_comments", {}).get(key, "")


def _init_comment_state(model: Dict, keys: List[Tuple]):
    """Seed the working comments from the uploaded file, once per key."""
    store = st.session_state.setdefault("re_comments", {})
    for k in keys:
        store.setdefault(k, _get_comment(model, k))
    _init_flag_state(model, keys)


# ------------------------------------------------------------------ #
#  Sentence flags: confirmed / uncertain                              #
# ------------------------------------------------------------------ #
#  "confirmed" — the annotator is done with the sentence; "uncertain" —
#  they want it looked at again. Independent of each other: a sentence
#  can be finished and still doubtful. Exported as `"confirmed": true` /
#  `"uncertain": true` only when set, like the comment. A triplet carries
#  its own `"uncertain": true` the same way.
#  "guideline_notes_closed" — the annotator collapsed the sentence's
#  guideline notes at some point (the hint experiment's exposure record;
#  set by the page, never by a checkbox).
# ------------------------------------------------------------------ #

SENTENCE_FLAGS = ("confirmed", "uncertain", "guideline_notes_closed")


def _flag_store(flag: str) -> Dict[Tuple, bool]:
    return st.session_state.setdefault(f"re_{flag}", {})


def _cur_flag(key: Tuple, flag: str) -> bool:
    return bool(st.session_state.get(f"re_{flag}", {}).get(key, False))


def _set_flag(key: Tuple, flag: str, value: bool):
    _flag_store(flag)[key] = bool(value)


def _init_flag_state(model: Dict, keys: List[Tuple]):
    """Seed from the uploaded file (an exported file read back in carries
    them), once per key, so nothing restored from disk is overwritten."""
    for flag in SENTENCE_FLAGS:
        store = _flag_store(flag)
        for k in keys:
            store.setdefault(k, any(bool(d.get(flag)) for d in model.get(k, [])))


def _first_unconfirmed(keys: List[Tuple]) -> Optional[int]:
    """Position of the first sentence in the file not yet confirmed — where
    the work stopped, whatever was skipped ahead to after it."""
    for i, k in enumerate(keys):
        if not _cur_flag(k, "confirmed"):
            return i
    return None


def _get_coref(model: Dict, key: Tuple) -> List[Dict]:
    """Return the precomputed coreference glosses for a (doc_id, sent_idx) key.

    Written by scripts/add_coref_annotations.py as a per-sentence "coref" list:
        {"start_char": .., "end_char": .., "text": "They",
         "antecedent": "additional links", "kind": "pronoun",
         "confidence": "high", "antecedent_sentence": 2,
         "antecedent_offset": -1}
    "antecedent_sentence" is this page's 1-based sentence number for the
    referent (null when it was filtered out of the file); "antecedent_offset" is
    the older relative position in the source document.
    Files produced before coref existed simply have no key, and the page then
    renders exactly as it did before."""
    for sent_dict in model.get(key, []):
        coref = sent_dict.get("coref", [])
        if coref:
            return coref
    return []


def _get_guideline_hints(model: Dict, key: Tuple) -> List[Dict]:
    """The guideline-rule hints for a (doc_id, sent_idx) key, [] when the file
    has none — files without the key render exactly as before."""
    for sent_dict in model.get(key, []):
        gh = sent_dict.get("guideline_hints", [])
        if gh:
            return gh
    return []


def _render_guideline_hints(text: str, guide_hints: List[Dict],
                            cur_key: Tuple | None = None, on_closed=None):
    """The rules attached to this sentence's hinted spans, printed under it.

    Open on every sentence, so exposure is fixed by the input file, which is
    what the randomization assigns. The annotator may collapse the block; the
    widget is keyed per sentence (it opens again on the next one), and closing
    it sets the sentence's "guideline_notes_closed" flag, exported so the
    analysis knows where the notes may not have been read. `on_closed` is
    called once when the flag is first set (to autosave)."""
    if not guide_hints:
        return
    by_rule: Dict[str, Dict] = {}
    for g in guide_hints:
        # One note per distinct text: the same rule can carry different label
        # definitions on two spans of one sentence.
        r = by_rule.setdefault((g.get("rule_id", ""), g.get("rule_text", "")),
                               {"g": g, "spans": []})
        # the words outlined in the sentence, so the chip matches the outline
        shown = [text[a:b] for a, b in _hint_ranges(g)] if g.get("outline") else \
            [g.get("text") or "".join(text[a:b] for a, b in _hint_ranges(g))]
        for span in shown:
            if span and span not in r["spans"]:
                r["spans"].append(span)
    label = "Guideline note" + ("s" if len(by_rule) > 1 else "") + f" ({len(by_rule)})"
    wkey = None
    if cur_key is not None:
        wkey = (f"re_notes_{st.session_state.get('re_session_gen', 0)}_"
                f"{_safe_dirname_re(str(cur_key[0]))}_{cur_key[1]}")
    box = st.expander(label, expanded=True, key=wkey, icon=":material/error:",
                      on_change="rerun" if wkey else "ignore")
    if (wkey and box.open is False and cur_key is not None
            and not _cur_flag(cur_key, "guideline_notes_closed")):
        _set_flag(cur_key, "guideline_notes_closed", True)
        if on_closed:
            on_closed()
    with box:
        # The box keeps the sentence and the triplets within reach: it scrolls
        # inside itself past this height instead of pushing the form two
        # screens down. (The note links scroll inside it too.)
        if wkey:
            st.markdown(
                f'<style>.st-key-{wkey} [data-testid="stExpanderDetails"]'
                '{max-height:340px;overflow-y:auto}</style>',
                unsafe_allow_html=True)
        for r in by_rule.values():
            g = r["g"]
            spans_html = ", ".join(
                f'<span style="outline:2px solid #f9a825;outline-offset:1px;'
                f'border-radius:3px;padding:0 3px">{html_mod.escape(x)}</span>'
                for x in r["spans"])
            st.markdown(
                f'<div id="{_note_anchor(g)}" class="re-gnote" '
                f'style="font-size:13px;margin:4px 0 2px 0">{spans_html}'
                f'<span style="color:#888;margin:0 6px">→</span>'
                f'<b>{html_mod.escape(g.get("rule_title", ""))}</b></div>',
                unsafe_allow_html=True)
            st.markdown(g.get("rule_text", ""))


def _file_has_coref(model: Dict, keys: List[Tuple]) -> bool:
    """True when the uploaded file carries any coref gloss at all. Drives
    whether the toggle is offered: it has to be a property of the file, not of
    the current sentence, or the widget would vanish on every sentence without
    a gloss and lose the annotator's choice."""
    cached = st.session_state.get("re_coref_in_file")
    if cached is None:
        cached = any(_get_coref(model, k) for k in keys)
        st.session_state["re_coref_in_file"] = cached
    return cached


def _get_text(model: Dict, key: Tuple) -> str:
    for sent_dict in model.get(key, []):
        t = sent_dict.get("text", "")
        if t:
            return t
    return ""


# ------------------------------------------------------------------ #
#  Editable entity list                                               #
# ------------------------------------------------------------------ #
#  The uploaded file's spans are only a starting point: annotators may
#  fix a wrong type/boundary or add an entity the entity-annotation pass
#  missed.  `st.session_state.ent_gold[key]` holds the working copy that
#  everything else (highlighting, E1/E2 pickers, export) reads from; the
#  uploaded model is never mutated.
# ------------------------------------------------------------------ #

def _normalize_entity_type(text: str) -> str:
    """Normalize a free-typed entity type to the schema's convention
    (upper case, words joined by underscores), e.g. "biotic  entity" -> "BIOTIC_ENTITY"."""
    safe = re_mod.sub(r"[^A-Za-z0-9 _-]+", " ", text)
    return re_mod.sub(r"[\s_]+", "_", safe).strip("_").upper()


def _off(sp: Dict, field: str, default: int = -1) -> int:
    """Offset as an int. Uploaded spans can carry an explicit null offset, so
    a plain sp.get(field, default) is not enough."""
    v = sp.get(field)
    return default if v is None else int(v)


def _is_virtual(sp: Dict) -> bool:
    """True for entities that are not a literal slice of the sentence."""
    if sp.get("virtual"):
        return True
    return _off(sp, "start_char") < 0 or _off(sp, "end_char") < 0


def _init_ent_state(model: Dict, keys: List[Tuple]):
    """Seed the working entity lists from the uploaded file (deep copy, so
    edits never touch the parsed model) and make sure every span carries a
    unique uid, which both the widget keys and the relation endpoints rely on.
    Uploaded files do reuse a uid for two different spans (25 such spans in
    Mark's file), so re-issue those instead of trusting the file."""
    store = st.session_state.setdefault("ent_gold", {})
    seen = {sp["uid"] for k in keys for sp in store.get(k, []) if sp.get("uid")}
    for k in keys:
        if k in store:
            continue
        spans = copy.deepcopy(_get_spans(model, k))
        for sp in spans:
            from_file = sp.get("uid")
            if not from_file or from_file in seen:
                if from_file:
                    # Keep the file's uid for traceability back to the source
                    # entity annotation.
                    sp["uid_from_file"] = from_file
                new = _uid()
                while new in seen:
                    new = _uid()
                sp["uid"] = new
            seen.add(sp["uid"])
        store[k] = spans


def _cur_spans(key: Tuple) -> List[Dict]:
    return st.session_state.get("ent_gold", {}).get(key, [])


def _bump_ent_ver(key: Tuple):
    """Invalidate widget keys that depend on the entity list, so the E1/E2
    pickers remount instead of keeping a now-stale index."""
    vers = st.session_state.setdefault("re_ent_ver", {})
    vers[key] = vers.get(key, 0) + 1


def _ent_ver(key: Tuple) -> int:
    return st.session_state.get("re_ent_ver", {}).get(key, 0)


def _bump_rel_ver(key: Tuple):
    """Same idea for the relation list: once a triplet is gone, the argument
    pickers must not still be holding a reference to it."""
    vers = st.session_state.setdefault("re_rel_ver", {})
    vers[key] = vers.get(key, 0) + 1


def _args_ver(key: Tuple) -> str:
    """Widget-key suffix for anything whose options are the sentence's
    entities and triplets."""
    rel_ver = st.session_state.get("re_rel_ver", {}).get(key, 0)
    return f"{_ent_ver(key)}_{rel_ver}"


def _entity_type_options(*extra: str) -> List[str]:
    """Schema types first (palette order), then any type seen in the uploaded
    file or typed by the annotator this session, then whatever `extra` needs
    to be selectable (the value currently stored on the span being edited)."""
    options = list(_TYPE_COLORS.keys())
    seen = st.session_state.get("re_entity_types", [])
    for t in list(seen) + [e for e in extra if e]:
        if t and t not in options:
            options.append(t)
    return options


def _remember_entity_type(t: str):
    if not t:
        return
    seen = st.session_state.setdefault("re_entity_types", [])
    if t not in seen:
        seen.append(t)


def _collect_entity_types(model: Dict) -> List[str]:
    """Every entity type present in the uploaded file, so retyping an entity
    can pick from the file's own inventory and not just the fixed palette."""
    found = []
    for sent_dicts in model.values():
        for sent in sent_dicts:
            for sp in sent.get("spans", []) or []:
                t = sp.get("type")
                if t and t not in found:
                    found.append(t)
    return sorted(found)


# ------------------------------------------------------------------ #
#  Relation arguments                                                 #
# ------------------------------------------------------------------ #
#  An argument of a relation is a *reference*: either an entity, or an
#  already annotated triplet.  Linking triplets is what makes a
#  hyper-relation, e.g.
#      ⟨warming CAUSES forest loss⟩ --DURING--> ⟨dry season⟩
#  References are (kind, uid) pairs resolved against the working entity
#  list and this sentence's relations, so editing an entity or retyping a
#  triplet shows through everywhere it is used.  The embedded e1/e2 dicts
#  are kept as a fallback snapshot for relations recorded before uids
#  were stored, and 'kind' defaults to "entity" for the same reason.
#
#  Arguments can only reference relations that already exist, so the
#  reference graph is a DAG by construction and the recursive walks below
#  terminate; _MAX_REL_DEPTH is a belt-and-braces cap.
# ------------------------------------------------------------------ #

_MAX_REL_DEPTH = 12

ENTITY_KIND = "entity"
RELATION_KIND = "relation"


def _rel_by_uid(key: Tuple, uid: str) -> Dict | None:
    for rel in st.session_state.get("rel_gold", {}).get(key, []):
        if rel.get("uid") == uid:
            return rel
    return None


def _endpoint_ref(rel: Dict, side: str) -> Tuple[str, str]:
    """The (kind, uid) reference a relation holds on one side."""
    return rel.get(f"{side}_kind", ENTITY_KIND), rel.get(f"{side}_uid", "")


def _resolve_endpoint(key: Tuple, rel: Dict, side: str, _depth: int = 0) -> Dict:
    """Resolve one argument to a self-describing dict: an entity resolves to
    its span, a triplet to a nested {relation, e1, e2} record."""
    kind, uid = _endpoint_ref(rel, side)
    if kind == RELATION_KIND and uid and _depth < _MAX_REL_DEPTH:
        inner = _rel_by_uid(key, uid)
        if inner is not None:
            return {
                "kind": RELATION_KIND,
                "uid": uid,
                "relation": inner.get("relation", ""),
                "property": inner.get("property", ""),
                # A readable rendering of the triplet, so a consumer that
                # only knows about entity endpoints still gets something
                # printable out of the 'text' field it expects.
                "text": _triplet_text(key, inner, _depth + 1),
                "e1": _resolve_endpoint(key, inner, "e1", _depth + 1),
                "e2": _resolve_endpoint(key, inner, "e2", _depth + 1),
            }
    if kind == ENTITY_KIND and uid:
        for sp in _cur_spans(key):
            if sp.get("uid") == uid:
                return sp
    return rel.get(side, {}) or {}


def _triplet_text(key: Tuple, rel: Dict, _depth: int = 0) -> str:
    """"a --RELATION--> b", with nested triplets in angle brackets."""
    if _depth >= _MAX_REL_DEPTH:
        return "…"

    def side_text(side: str) -> str:
        kind, uid = _endpoint_ref(rel, side)
        if kind == RELATION_KIND and uid:
            inner = _rel_by_uid(key, uid)
            if inner is not None:
                return f"⟨{_triplet_text(key, inner, _depth + 1)}⟩"
        resolved = _resolve_endpoint(key, rel, side, _depth + 1)
        return resolved.get("text", "?")

    return f"{side_text('e1')} --{rel.get('relation', '')}--> {side_text('e2')}"


def _relation_level(key: Tuple, rel: Dict, _depth: int = 0) -> int:
    """0 for a plain entity-entity triplet, 1 + the deepest argument level
    for a hyper-relation."""
    if _depth >= _MAX_REL_DEPTH:
        return _depth
    levels = [0]
    for side in ("e1", "e2"):
        kind, uid = _endpoint_ref(rel, side)
        if kind == RELATION_KIND and uid:
            inner = _rel_by_uid(key, uid)
            if inner is not None:
                levels.append(1 + _relation_level(key, inner, _depth + 1))
    return max(levels)


def _is_hyper(rel: Dict) -> bool:
    return any(_endpoint_ref(rel, side)[0] == RELATION_KIND
               for side in ("e1", "e2"))


def _dependent_rel_uids(key: Tuple, kind: str, uid: str) -> List[str]:
    """Uids of the relations that would be left dangling if the given entity
    or relation went away — direct users plus, transitively, the
    hyper-relations built on top of them."""
    rels = st.session_state.get("rel_gold", {}).get(key, [])
    doomed: List[str] = []
    frontier = [(kind, uid)]
    while frontier:
        k, u = frontier.pop()
        for rel in rels:
            r_uid = rel.get("uid")
            if not r_uid or r_uid in doomed:
                continue
            if any(_endpoint_ref(rel, side) == (k, u) for side in ("e1", "e2")):
                doomed.append(r_uid)
                frontier.append((RELATION_KIND, r_uid))
    return doomed


# ------------------------------------------------------------------ #
#  Export                                                             #
# ------------------------------------------------------------------ #

def export_relations_jsonl(model: Dict, keys: List[Tuple]) -> str:
    """
    Produce a JSONL where every sentence has both its (possibly edited)
    'spans' and the annotated 'relations' list.
    Output format per sentence:
        {
          "text": "...",
          "spans": [...],
          "relations": [
            {"uid": "...", "relation": "HAS_PROPERTY",
             "e1_kind": "entity", "e1_uid": "...", "e1": {span dict},
             "e2_kind": "entity", "e2_uid": "...", "e2": {span dict},
             "text": "a --HAS_PROPERTY--> b", "level": 0,
             "property": "Negation", "note": "..."}
          ]
        }
    'spans' are the annotator's working entities: edited spans carry
    'edited_by' plus an 'original' snapshot, added ones 'added_by'.
    e1/e2 are re-resolved by uid, so a relation always exports the current
    state of what it links.

    'property' is an optional qualifier on the relation itself (one of
    RELATION_PROPERTIES or a label the annotator typed); "" when unset.

    An argument with "kind": "relation" is a hyper-relation argument: another
    triplet, nested inline as {"kind": "relation", "uid", "relation", "text",
    "e1", "e2"} and also present as a top-level entry of this same list.
    'level' is 0 for entity-entity triplets and 1 + the deepest argument
    level above that, so consumers that only model binary entity relations
    can filter on `level == 0`.
    """
    buf = io.StringIO()
    docs: Dict[str, List[Tuple[int, Tuple]]] = defaultdict(list)
    for key in keys:
        doc_id, sent_idx = key
        docs[doc_id].append((sent_idx, key))

    for doc_id, items in docs.items():
        items.sort(key=lambda t: t[0])
        sentences = []
        for sent_idx, key in items:
            text = _get_text(model, key)
            spans = _cur_spans(key) if "ent_gold" in st.session_state \
                else _get_spans(model, key)
            rels = []
            for rel in st.session_state.rel_gold.get(key, []):
                out = dict(rel)
                out.setdefault("e1_kind", ENTITY_KIND)
                out.setdefault("e2_kind", ENTITY_KIND)
                # Stable schema for relations recorded before properties
                # existed, so consumers can read the field unconditionally.
                out.setdefault("property", "")
                out["e1"] = _resolve_endpoint(key, rel, "e1")
                out["e2"] = _resolve_endpoint(key, rel, "e2")
                out["text"] = _triplet_text(key, rel)
                out["level"] = _relation_level(key, rel)
                rels.append(out)
            sent_out = {
                "text": text,
                "spans": spans,
                "relations": rels,
            }
            # Only when there is one: a "comment": "" on every sentence would
            # add a key to files that never used the field.
            comment = _cur_comment(key)
            if comment:
                sent_out["comment"] = comment
            for flag in SENTENCE_FLAGS:
                if _cur_flag(key, flag):
                    sent_out[flag] = True
            # Which guideline hints were on screen, so an export can be checked
            # against the assignment it was annotated under. Absent when none.
            shown = [g.get("hint_id") for g in _get_guideline_hints(model, key)]
            if shown:
                sent_out["guideline_hints_shown"] = shown
            sentences.append(sent_out)
        buf.write(json.dumps({"doc_id": doc_id, "sentences": sentences},
                              ensure_ascii=False) + "\n")
    return buf.getvalue()


# ------------------------------------------------------------------ #
#  Entity editing UI                                                  #
# ------------------------------------------------------------------ #

def _find_occurrences_re(text: str, query: str, window: int = 40) -> List[Dict]:
    """All case-sensitive occurrences of `query` in `text`, each with a
    bracketed context preview (same helper as the NER page's add-span box)."""
    out: List[Dict] = []
    if not query:
        return out
    start = 0
    while True:
        i = text.find(query, start)
        if i == -1:
            break
        j = i + len(query)
        left, right = max(0, i - window), min(len(text), j + window)
        out.append({
            "start": i, "end": j,
            "preview": f"{text[left:i]}[ {text[i:j]} ]{text[j:right]}",
        })
        start = i + 1
    return out


def _offset_preview_html(text: str, a: int, b: int, window: int = 45) -> str:
    """The slice [a,b) highlighted inside its surrounding context."""
    left, right = max(0, a - window), min(len(text), b + window)
    return (
        '<div style="font-size:12px;color:#444;background:#f7f9ff;'
        'border:1px solid #dbe1ff;border-radius:6px;padding:4px 8px;'
        'white-space:pre-wrap;word-break:break-word">'
        f'{"…" if left > 0 else ""}{html_mod.escape(text[left:a])}'
        '<mark style="background:#fff59d;border-radius:3px;padding:0 2px">'
        f'{html_mod.escape(text[a:b])}</mark>'
        f'{html_mod.escape(text[b:right])}{"…" if right < len(text) else ""}'
        '</div>'
    )


def _offsets_match_sentence(sp: Dict, text: str) -> bool:
    """False when a span's offsets do not address its own text in the
    sentence — a handful of uploaded spans point outside their sentence."""
    if _is_virtual(sp):
        return True
    a, b = _off(sp, "start_char", 0), _off(sp, "end_char", 0)
    if not (0 <= a < b <= len(text)):
        return False
    return text[a:b] == sp.get("text", "")


def _entity_chip_html(i: int, sp: Dict, text: str = "") -> str:
    """One line of the entity index: E-number, coloured text chip, type,
    concept gloss and an edited/added/offset-problem marker."""
    bg, fg = _span_color(sp.get("type", ""))
    out = (
        f'<span style="color:#aaa;font-size:10px;margin-right:6px">E{i+1}</span>'
        f'<span style="background:{bg};color:{fg};border-radius:4px;'
        f'padding:2px 7px;font-size:12px;font-weight:500;margin-right:6px">'
        f'{html_mod.escape(sp.get("text", ""))}</span>'
        f'<span style="font-size:11px;color:#888">'
        f'{html_mod.escape(sp.get("type", ""))}</span>'
    )
    concept_text = sp.get("concept_text")
    if concept_text and concept_text != sp.get("text"):
        out += (
            f'<span style="font-size:11px;color:#666;margin-left:8px">'
            f'→ concept: <i>{html_mod.escape(concept_text)}</i></span>'
        )
    marker = ""
    if sp.get("added_by"):
        marker = "added"
    elif sp.get("edited_by"):
        marker = "edited"
    if _is_virtual(sp):
        marker = f"{marker}, virtual" if marker else "virtual"
    if marker:
        out += (
            f'<span style="font-size:10px;color:#8e6b00;background:#fff8e1;'
            f'border:1px solid #ffe082;border-radius:3px;padding:1px 5px;'
            f'margin-left:8px">{marker}</span>'
        )
    if text and not _offsets_match_sentence(sp, text):
        out += (
            '<span style="font-size:10px;color:#b71c1c;background:#ffebee;'
            'border:1px solid #ef9a9a;border-radius:3px;padding:1px 5px;'
            'margin-left:8px" title="This span\'s offsets do not match its '
            'text in this sentence — fix them in the editor below.">'
            'check offsets</span>'
        )
    return out


def _entity_chip_compact_html(i: int, sp: Dict, text: str = "") -> str:
    """The read-only (edit mode off) rendering of one entity: one row per
    entity — E-number, text chip and type — without the per-entity editor and
    expander that edit mode adds. Concept and edited/added/virtual/offset flags
    move into the tooltip and a small marker; switch edit mode on to see them
    spelled out."""
    bg, fg = _span_color(sp.get("type", ""))
    tips = [sp.get("type", "")]
    concept_text = sp.get("concept_text")
    if concept_text and concept_text != sp.get("text"):
        tips.append(f"concept: {concept_text}")

    flags = []
    if sp.get("added_by"):
        flags.append("added")
    elif sp.get("edited_by"):
        flags.append("edited")
    if _is_virtual(sp):
        flags.append("virtual")
    offsets_bad = bool(text) and not _offsets_match_sentence(sp, text)
    if offsets_bad:
        flags.append("check offsets")
    tips.extend(flags)

    marker = ""
    if offsets_bad:
        marker = '<span style="color:#b71c1c;font-size:11px">⚠</span>'
    elif flags:
        marker = '<span style="color:#c8a415;font-size:11px">•</span>'

    return (
        # One entity per row: flex, so the E-number column stays put and a long
        # entity text pushes the type sideways instead of wrapping under it.
        '<div style="display:flex;align-items:baseline;gap:6px;padding:2px 0">'
        f'<span title="{html_mod.escape(" / ".join(t for t in tips if t))}" '
        'style="display:flex;align-items:baseline;gap:6px;min-width:0">'
        f'<span style="color:#aaa;font-size:10px;flex:none">E{i+1}</span>'
        f'<span style="background:{bg};color:{fg};border-radius:4px;'
        f'padding:1px 6px;font-size:12px;font-weight:500">'
        f'{html_mod.escape(sp.get("text", ""))}</span>'
        f'<span style="font-size:10px;color:#999">'
        f'{html_mod.escape(sp.get("type", ""))}</span>'
        f'{marker}</span></div>'
    )


def _relation_badge_html(rel_type: str) -> str:
    return (
        '<span style="background:#f0f0f0;color:#444;border-radius:4px;'
        'padding:2px 7px;font-size:11px;font-weight:500;'
        f'border:0.5px solid #ccc">{html_mod.escape(rel_type)}</span>'
    )


def _property_badge_html(prop: str) -> str:
    return (
        '<span style="background:#fff3e0;color:#8a4b00;border-radius:4px;'
        'padding:2px 6px;font-size:10px;font-weight:600;'
        'border:0.5px solid #ffcc80" title="Relation property">'
        f'{html_mod.escape(prop)}</span>'
    )


def _entity_ref_chip_html(sp: Dict, show_type: bool = False) -> str:
    """An argument chip. `show_type` spells the entity type out beside the text.

    Colour alone carries the type elsewhere, which works when the entity list is
    on screen to read the colours against. Triplet mode drops that list, so the
    type has to be legible in the triplet itself — it is the thing being reviewed.
    """
    bg, fg = _span_color(sp.get("type", ""))
    concept = html_mod.escape(sp.get("concept_text") or "")
    title = f' title="concept: {concept}"' if concept else ""
    type_html = ""
    if show_type and sp.get("type"):
        type_html = (
            f'<span style="opacity:.75;font-size:10px;font-weight:600;'
            f'margin-left:5px">{html_mod.escape(sp["type"])}</span>'
        )
    return (
        f'<span style="background:{bg};color:{fg};border-radius:4px;'
        f'padding:2px 7px;font-size:12px;font-weight:500"{title}>'
        f'{html_mod.escape(sp.get("text", ""))}{type_html}</span>'
    )


def _endpoint_html(res: Dict, t_num: Dict[str, int] | None = None,
                   depth: int = 0, show_type: bool = False) -> str:
    """Render a resolved argument: an entity chip, or — for a hyper-relation
    argument — the whole nested triplet boxed inline, recursively."""
    if res.get("kind") != RELATION_KIND:
        return _entity_ref_chip_html(res, show_type)
    if depth >= _MAX_REL_DEPTH:
        return '<span style="font-size:12px;color:#888">…</span>'
    tag = ""
    n = (t_num or {}).get(res.get("uid"))
    if n:
        tag = (f'<span style="color:#5c6bc0;font-size:10px;font-weight:600">'
               f'T{n}</span>')
    return (
        '<span style="display:inline-flex;align-items:center;gap:4px;'
        'flex-wrap:wrap;border:1px dashed #7986cb;background:#eef1ff;'
        'border-radius:7px;padding:2px 6px">'
        + tag
        + _endpoint_html(res.get("e1", {}), t_num, depth + 1, show_type)
        + '<span style="font-size:12px;color:#888">→</span>'
        + _relation_badge_html(res.get("relation", ""))
        + '<span style="font-size:12px;color:#888">→</span>'
        + _endpoint_html(res.get("e2", {}), t_num, depth + 1, show_type)
        + (_property_badge_html(res["property"]) if res.get("property") else "")
        + '</span>'
    )


def _entity_label(i: int, sp: Dict) -> str:
    """Plain-text entity label for the E1/E2 pickers."""
    label = f"E{i+1} — {sp.get('text','')} ({sp.get('type','')})"
    concept_text = sp.get("concept_text")
    if concept_text and concept_text != sp.get("text"):
        label += f" → concept: {concept_text}"
    return label


def _entity_label_plain(i: int, sp: Dict) -> str:
    """Entity label WITHOUT its type, for triplet mode.

    The type sits in its own dropdown beside the argument there, so repeating it
    in the option text would show it twice and make the two disagree while the
    dropdown is open."""
    label = f"E{i+1} — {sp.get('text','')}"
    concept_text = sp.get("concept_text")
    if concept_text and concept_text != sp.get("text"):
        label += f" → concept: {concept_text}"
    return label


def _entity_type_picker(sp_type: str, key_root: str,
                        require_choice: bool = False) -> str:
    """Type selectbox + free-text fallback; returns the chosen type ("" if
    nothing is chosen yet, or a custom type was selected but not typed).
    `require_choice` starts empty instead of preselecting a type, so adding an
    entity cannot silently inherit whatever sits first in the list."""
    options = _entity_type_options(sp_type)
    sel = st.selectbox(
        "Entity type",
        options=options + [_CUSTOM_TYPE_SENTINEL],
        index=None if require_choice else
              (options.index(sp_type) if sp_type in options else 0),
        placeholder="Choose an entity type…" if require_choice else None,
        key=f"{key_root}_type",
    )
    if sel is None:
        return ""
    if sel != _CUSTOM_TYPE_SENTINEL:
        return sel
    typed = st.text_input(
        "New entity type (e.g. BIOTIC_COLLECTIVE_ENTITY)",
        key=f"{key_root}_type_custom",
    )
    new_type = _normalize_entity_type(typed)
    if typed and not new_type:
        st.warning("Enter at least one letter or number for the new entity type.")
    return new_type


def _entity_state_sig(sp: Dict) -> str:
    """A short fingerprint of what an editor shows about an entity: its
    boundaries, text, type, concept and virtual flag.

    Goes into the widget keys of every editor of that entity. One entity is
    usually open in several editors at once (its row under Entities and every
    triplet that uses it), and Streamlit restores each keyed widget's own last
    value: without the fingerprint, saving in one editor would leave the
    others holding the old span, ready to write it back on their next Save.
    With it, every editor of the entity remounts on the saved state."""
    raw = json.dumps([sp.get("start_char"), sp.get("end_char"), sp.get("text"),
                      sp.get("type"), sp.get("concept_text"),
                      bool(sp.get("virtual"))], ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]


def _snapshot_original(sp: Dict):
    """Record the entity as the file had it, once, before its first edit."""
    if "original" not in sp:
        sp["original"] = {
            k: sp.get(k) for k in
            ("start_char", "end_char", "type", "text", "concept_text")
            if k in sp
        }


def _span_words_inputs(text: str, sp: Dict, key_root: str,
                       words_label: str = "Entity words — extend or trim them, "
                                          "exactly as they appear in the sentence"
                       ) -> Tuple[int, int, str, bool]:
    """The boundary editor of an entity anchored in the sentence, shared by
    the Entities panel and the triplet boxes. Returns (start, end, text, ok).

    Boundaries are edited as words, not as character offsets: the annotator
    extends or trims the text and the offsets follow from where it occurs in
    the sentence. Offsets by hand stay available for the few spans whose
    stored offsets do not address their own text."""
    if _is_virtual(sp):
        # Anchoring a virtual entity: offer the first occurrence of its text
        # as the starting point.
        found = _find_occurrences_re(text, sp.get("text", ""))
        cur_a, cur_b = ((found[0]["start"], found[0]["end"]) if found else (0, 0))
        if not found:
            st.caption("Its text does not occur in the sentence — set the "
                       "offsets by hand.")
    else:
        cur_a = _off(sp, "start_char", 0)
        cur_b = _off(sp, "end_char", 0)
    cur_ok = 0 <= cur_a < cur_b <= len(text)
    cur_text = text[cur_a:cur_b] if cur_ok else (sp.get("text", "") or "")
    words = st.text_input(
        words_label,
        value=cur_text, key=f"{key_root}_words",
        help="The boundaries follow the words: to widen the entity type the "
             "neighbouring word in too, to narrow it delete a word. "
             "Case-sensitive.",
    ).strip()
    matches = _find_occurrences_re(text, words) if words else []
    by_hand = st.checkbox(
        "Set character offsets by hand instead",
        value=not cur_ok, key=f"{key_root}_byhand",
    )
    if by_hand:
        # A few spans in the uploaded files point outside their sentence; the
        # bound has to admit the stored value so the editor can show it and
        # the annotator can repair it.
        hi = max(len(text), cur_a, cur_b)
        c_a, c_b = st.columns(2)
        with c_a:
            new_a = int(st.number_input(
                "Start char", min_value=0, max_value=hi,
                value=max(0, cur_a), step=1, key=f"{key_root}_a",
            ))
        with c_b:
            new_b = int(st.number_input(
                "End char", min_value=0, max_value=hi,
                value=max(0, cur_b), step=1, key=f"{key_root}_b",
            ))
    elif matches:
        # The occurrence overlapping the current span, else the first.
        default = next((k for k, m in enumerate(matches)
                        if m["start"] < cur_b and m["end"] > cur_a), 0)
        pick = default
        if len(matches) > 1:
            pick = st.selectbox(
                "Which occurrence?", options=list(range(len(matches))),
                index=default, key=f"{key_root}_pick",
                format_func=lambda k: matches[k]["preview"],
            )
        new_a, new_b = matches[pick]["start"], matches[pick]["end"]
    else:
        new_a, new_b = cur_a, cur_b
        if words:
            st.warning("Those words do not occur in the sentence (the match is "
                       "case-sensitive). Fix them, or set the offsets by hand.")
    offsets_ok = 0 <= new_a < new_b <= len(text)
    if offsets_ok:
        st.markdown(_offset_preview_html(text, new_a, new_b),
                    unsafe_allow_html=True)
    elif new_b > len(text) or new_a > len(text):
        st.warning(f"Offsets fall outside this sentence "
                   f"(it is {len(text)} characters long).")
    else:
        st.warning("Start char must be smaller than end char.")
    new_text = text[new_a:new_b] if offsets_ok else sp.get("text", "")
    return new_a, new_b, new_text, offsets_ok


def _inline_entity_span_editor(model: Dict, keys: List[Tuple], cur_key: Tuple,
                               ref: Tuple[str, str], key_root: str,
                               username: str, text: str, side_label: str = "E1",
                               rel_uid: str = "") -> None:
    """The span of a triplet argument, editable inside the triplet's box.

    Edits the ENTITY, like the type picker beside it: every triplet that uses
    the entity, the sentence, the graph and the export follow, because they all
    resolve the argument by uid. Saved with its own button rather than on every
    keystroke, since a half-typed boundary is not an edit. Virtual entities
    (no place in the sentence) get their text edited instead. Anchoring or
    un-anchoring one, the concept text and deleting stay in the Entities panel."""
    kind, uid = ref
    if kind != ENTITY_KIND:
        return
    sp = next((x for x in _cur_spans(cur_key) if x.get("uid") == uid), None)
    if sp is None:
        return
    root = f"{key_root}_span_{uid}_{_entity_state_sig(sp)}"
    if _is_virtual(sp):
        new_text = st.text_input(
            f"{side_label} text (virtual — not in the sentence)",
            value=sp.get("text", ""), key=f"{root}_vtext",
        ).strip()
        updates = {"text": new_text}
        can_save = bool(new_text) and new_text != sp.get("text", "")
    else:
        new_a, new_b, new_text, ok = _span_words_inputs(
            text, sp, root,
            words_label=f"{side_label} words — extend or trim them",
        )
        updates = {"start_char": new_a, "end_char": new_b, "text": new_text}
        can_save = bool(ok and (int(new_a) != _off(sp, "start_char")
                                or int(new_b) != _off(sp, "end_char")
                                or new_text != sp.get("text", "")))
    used = _dependent_rel_uids(cur_key, ENTITY_KIND, uid)
    if len(used) > 1:
        st.caption(f"Used in {len(used)} triplets — the new span applies to "
                   f"all of them.")
    # `can_save` is re-checked after the click, not just on the button: an
    # invalid edit must never be written even if the click gets through.
    if st.button(f"Save {side_label} span", key=f"{root}_save",
                 disabled=not can_save) and can_save:
        _snapshot_original(sp)
        sp.update(updates)
        sp["edited_by"] = username
        _bump_ent_ver(cur_key)
        if rel_uid:
            st.session_state["re_just_saved"] = rel_uid
        _maybe_autosave_re(model, keys)
        st.rerun()


def _inline_entity_type_editor(model: Dict, keys: List[Tuple], cur_key: Tuple,
                               ref: Tuple[str, str], key_root: str,
                               username: str, label: str = "Entity type") -> None:
    """Entity-type dropdown beside a triplet argument, editing the entity itself.

    Triplet mode has no entity list, so this is the only place a wrong type can
    be corrected — and correcting it has to change the ENTITY, not just this
    triplet: the same span typed two ways across two triplets is a contradiction
    the export cannot represent (relations resolve their endpoints by uid, so
    both would render with whichever type the entity ended up holding).

    Writes through exactly like the entity editor does: snapshot the pre-edit
    state in 'original' once, stamp 'edited_by', autosave.
    """
    kind, uid = ref
    if kind != ENTITY_KIND:
        # A triplet argument has no entity type of its own.
        st.selectbox(label, options=["—"], index=0, disabled=True,
                     key=f"{key_root}_notype")
        return
    sp = next((x for x in _cur_spans(cur_key) if x["uid"] == uid), None)
    if sp is None:
        return
    current = sp.get("type", "")
    options = _entity_type_options(current)
    # The key carries the entity AND its CURRENT type. The entity so that
    # switching argument shows that entity's own type; the type because one
    # entity is usually picked by several of these at once — the Add form's E1
    # and every current triplet it is the source of — and Streamlit restores
    # each widget's own last value by key. Without the type in the key, changing
    # one leaves the others holding the previous value, each rewrites it, and
    # the page reruns forever. Including it remounts every picker for that
    # entity on the new value, so the stale copies cannot fight back.
    # (Same idiom as the relation-property picker keyed on its stored value.)
    chosen = st.selectbox(
        label, options=options,
        index=options.index(current) if current in options else 0,
        key=f"{key_root}_enttype_{uid}_{current}",
    )
    if chosen and chosen != current:
        if "original" not in sp:
            sp["original"] = {
                k: sp.get(k) for k in
                ("start_char", "end_char", "type", "text", "concept_text")
                if k in sp
            }
        sp["type"] = chosen
        sp["edited_by"] = username
        _remember_entity_type(chosen)
        _bump_ent_ver(cur_key)
        _maybe_autosave_re(model, keys)
        st.rerun()


def _relation_property_picker(current: str, key_root: str,
                              label: str = "Relation property (optional)",
                              label_visibility: str = "visible"
                              ) -> Tuple[str, bool]:
    """Property selectbox + free-text fallback, as (property, pending).
    `pending` is True while "Custom" is selected but nothing usable has been
    typed yet: the caller must not read that as "no property" and clear /
    record an empty one."""
    options = _relation_property_options(current)
    all_options = [_NO_PROPERTY] + options + [_CUSTOM_PROPERTY_SENTINEL]
    sel = st.selectbox(
        label,
        options=all_options,
        index=all_options.index(current) if current in all_options else 0,
        key=f"{key_root}_prop",
        label_visibility=label_visibility,
        help="Optional qualifier on the relation itself, e.g. the sentence "
             "states that it does not hold.",
    )
    if sel != _CUSTOM_PROPERTY_SENTINEL:
        return ("" if sel == _NO_PROPERTY else sel), False
    typed = st.text_input(
        "New relation property (e.g. Uncertain)",
        key=f"{key_root}_prop_custom",
    )
    prop = _normalize_relation_property(typed)
    if typed and not prop:
        st.warning("Enter at least one letter or number for the new property.")
    return prop, not prop


def _antecedent_source(c: Dict, sent_no: int) -> str:
    """Where the referent was introduced, for the coreference panel.

    "antecedent_sentence" is the page's own 1-based sentence number — the one in
    "Sentence 12 / 155" and in the Jump-to box — so the annotator can go
    straight there. It is null when the referent sits in a sentence that was
    filtered out of this file, and absent entirely on files written before the
    field existed; those fall back to the relative "antecedent_offset", which
    cannot be turned into a number here (it counts positions in the full source
    document, and this file is a subset with gaps)."""
    off = c.get("antecedent_offset")
    if "antecedent_sentence" in c:
        no = c["antecedent_sentence"]
        if no is not None:
            return "same sentence" if no == sent_no else f"sentence {no}"
        # No page number to give, so say how far back it was in the source
        # document — enough to find it there if the annotator wants to.
        if isinstance(off, int) and off:
            return (f"not in this file ({abs(off)} sentence(s) "
                    f"{'earlier' if off < 0 else 'later'} in the source)")
        return "referent not in this file"

    if off == 0:
        return "same sentence"
    if isinstance(off, int):
        return f"{abs(off)} sentence(s) {'earlier' if off < 0 else 'later'} in the source"
    return ""


def _render_sentence(model: Dict, keys: List[Tuple], text: str,
                     spans: List[Dict], hints: List[Dict],
                     coref: List[Dict], sent_no: int,
                     guide_hints: List[Dict] | None = None,
                     edit_anchors: Dict[str, str] | None = None):
    """The 'Sentence' block: the highlighted sentence, plus — for files carrying
    precomputed coreference — the bracket glosses and a breakdown panel.

    The glosses are display-only: `_build_entity_html` injects them between
    fragments, so no offset in the sentence moves and nothing reaches the
    export. The toggle is session-wide (like edit mode) and keyed off the file
    rather than the current sentence, so it does not disappear on sentences that
    happen to have no anaphor."""
    # The click handler for span -> editor and icon -> note, plus the styles of
    # what they land on. Installed here because the sentence is drawn on every
    # page, hinted or not.
    comp = getattr(getattr(st, "components", None), "v1", None)
    if comp is not None:
        comp.html(_GNOTE_JS, height=0)
    st.markdown(_PAGE_CSS, unsafe_allow_html=True)
    show_coref = True
    if _file_has_coref(model, keys):
        sent_l, sent_r = st.columns([2, 1])
        with sent_l:
            st.markdown("#### Sentence")
        with sent_r:
            show_coref = st.toggle(
                "⇢ Show coref glosses", value=True, key="re_show_coref",
                help="Show the resolved referent in brackets after each "
                     "referring expression, e.g. \"It [mountain range] …\". "
                     "Automatic and display-only — the brackets are not part "
                     "of the sentence and are never exported.",
            )
    else:
        st.markdown("#### Sentence")

    shown_coref = coref if show_coref else None
    if hasattr(st, "html"):
        st.html(_build_entity_html(text, spans, hints, shown_coref, guide_hints,
                                   edit_anchors))
    else:
        st.components.v1.html(_build_entity_html(text, spans, hints, shown_coref,
                                                 guide_hints, edit_anchors),
                              height=200, scrolling=True)
    cur_key = keys[sent_no - 1] if 0 < sent_no <= len(keys) else None
    _render_guideline_hints(text, guide_hints or [], cur_key,
                            on_closed=lambda: _maybe_autosave_re(model, keys, touched=False))

    if not (coref and show_coref):
        return

    with st.expander(f"⇢ Coreference ({len(coref)})", expanded=False):
        st.caption("Automatic resolution, not gold — check it against the "
                   "sentence before relying on it for an argument.")
        for c in coref:
            meta = " · ".join(x for x in (
                str(c.get("kind", "")), str(c.get("confidence", "")),
                _antecedent_source(c, sent_no)) if x)
            st.markdown(
                f'<div style="padding:2px 0;font-size:12px">'
                f'<span style="text-decoration:underline;'
                f'text-decoration-style:dashed;text-decoration-color:#5b6a8a">'
                f'{html_mod.escape(c.get("text", ""))}</span>'
                f'<span style="color:#888;margin:0 6px">→</span>'
                f'<b>{html_mod.escape(c.get("antecedent", ""))}</b>'
                f'<span style="color:#aaa;margin-left:8px">'
                f'{html_mod.escape(meta)}</span></div>',
                unsafe_allow_html=True,
            )


def _dot_id(prefix: str, uid: str) -> str:
    """A DOT-safe node id. Uids are hex, but synthesized ones need escaping."""
    return f'"{prefix}_{re_mod.sub(chr(91) + "^A-Za-z0-9_" + chr(93), "_", str(uid))}"'


def _graph_dot(key: Tuple, rels: List[Dict]) -> str:
    """The sentence's triplets as a Graphviz digraph.

    Rendered from a DOT string rather than the graphviz python package: that
    package is not in deploy_annotate/requirements.txt and st.graphviz_chart
    draws a string client-side, so this adds no dependency to the image.

    Entities are boxes tinted by type; a hyper-relation's triplet argument is a
    dashed node the edge points at, which is the only way a graph can show an
    edge whose endpoint is itself an edge.
    """
    lines = [
        "digraph G {",
        "  rankdir=LR;",
        "  bgcolor=transparent;",
        # Graphviz's `size` only ever SHRINKS a drawing, never enlarges it, so
        # this is a ceiling rather than a target: a two-node triplet draws at its
        # natural size instead of being blown up to fill the width, and a dense
        # sentence is scaled down to fit. Without it the renderer stretches
        # whatever it has across the container, and the fewer the nodes the
        # bigger they get.
        #
        # Inches at 96 dpi, so this is about 1150x620 px — wide enough that a
        # busy sentence stays legible. No `ratio`: compress squeezed the layout
        # on top of the scaling and made even dense graphs small.
        f'  size="{_GRAPH_MAX_W_IN},{_GRAPH_MAX_H_IN}";',
        "  nodesep=0.28;",
        "  ranksep=0.5;",
        '  node [shape=box style="rounded,filled" fontname="Helvetica" '
        'fontsize=11 margin="0.11,0.07"];',
        '  edge [fontname="Helvetica" fontsize=10 color="#7986cb"];',
    ]
    seen_nodes = set()
    anchors = _triplet_edit_anchors(rels)

    def entity_node(sp: Dict) -> Optional[str]:
        uid = sp.get("uid")
        if not uid:
            return None
        nid = _dot_id("e", uid)
        if nid not in seen_nodes:
            seen_nodes.add(nid)
            bg, fg = _span_color(sp.get("type", ""))
            label = _dot_escape(sp.get("text", "") or "?")
            etype = _dot_escape(sp.get("type", ""))
            # Text only. The type was spelled out under it and cost more width
            # than it earned — the graph is for seeing the SHAPE of the
            # annotation, and the fill colour already carries the type, with the
            # full name on hover for when the colour is not enough.
            # URL: a click on the node opens the triplet box that edits the
            # entity (see _GNOTE_JS and _triplet_edit_anchors).
            lines.append(
                f'  {nid} [label="{label}", tooltip="{etype}", '
                f'fillcolor="{bg}" fontcolor="{fg}" color="{bg}" '
                f'URL="#{_dot_escape(anchors.get(uid) or f"eedit-{uid}")}"];')
        return nid

    def triplet_node(rel: Dict) -> Optional[str]:
        uid = rel.get("uid")
        if not uid:
            return None
        nid = _dot_id("t", uid)
        if nid not in seen_nodes:
            seen_nodes.add(nid)
            # The whole triplet, not just its relation: this node IS an argument
            # of the edge pointing at it, and "CAUSES" alone says nothing about
            # what causes what. _triplet_text recurses, so a triplet nested
            # inside this one comes through in its own angle brackets.
            #
            # Its "a --REL--> b" arrow is rewritten to "a → REL → b": _dot_escape
            # strips ">" (it is special inside a DOT HTML label), which would
            # otherwise silently eat the arrowhead and leave "a --REL-- b".
            text = re_mod.sub(r"--([A-Z0-9_]*)-->", r"→ \1 →", _triplet_text(key, rel))
            lines.append(
                f'  {nid} [label="{_dot_escape(text)}", tooltip="hyper-relation", '
                f'shape=box style="rounded,dashed,filled" fillcolor="#eef1ff" '
                f'fontcolor="#3949ab" color="#7986cb" fontsize=9 '
                f'URL="#trip-{_dot_escape(str(uid))}"];')
        return nid

    def side_node(rel: Dict, side: str) -> Optional[str]:
        kind, uid = _endpoint_ref(rel, side)
        if kind == RELATION_KIND and uid:
            inner = _rel_by_uid(key, uid)
            return triplet_node(inner) if inner else None
        return entity_node(_resolve_endpoint(key, rel, side))

    for rel in rels:
        a, b = side_node(rel, "e1"), side_node(rel, "e2")
        if not a or not b:
            continue
        label = _dot_escape(rel.get("relation", ""))
        prop = rel.get("property")
        if prop:
            label += f"\\n[{_dot_escape(prop)}]"
        # URL: a click on the edge or its label jumps to the triplet's row in
        # the list above, where it is edited.
        link = (f' URL="#trip-{_dot_escape(str(rel["uid"]))}" '
                f'tooltip="click to edit this triplet"' if rel.get("uid") else "")
        lines.append(f'  {a} -> {b} [label="{label}"{link}];')

    lines.append("}")
    return "\n".join(lines)


def _dot_escape(text: str) -> str:
    return (str(text).replace("\\", "").replace('"', "'")
            .replace("<", "").replace(">", "").replace("&", "and"))


_TOP_ANCHOR = "sentence-top"
_GRAPH_ANCHOR = "sentence-graph"

# Ceiling on the drawing, in inches at 96 dpi (~1150 x 620 px). Graphviz scales
# down to fit this and never up, so small graphs keep their natural size.
_GRAPH_MAX_W_IN = 12
_GRAPH_MAX_H_IN = 6.5


def _render_back_to_top():
    """Link back to the sentence header, for when the triplets run long.

    A link rather than a button: st.button reruns the script, which would cost a
    round trip and redraw everything to do what an anchor does for free.
    Right-aligned and small so it reads as navigation rather than an action.
    """
    st.markdown(
        f'<div style="text-align:right;margin:2px 0 8px 0">'
        f'<a href="#{_TOP_ANCHOR}" style="text-decoration:none;font-size:12px;'
        f'color:#5c6bc0;border:1px solid #c5cae9;border-radius:6px;'
        f'padding:3px 10px;background:#eef1ff">↑ Back to sentence</a></div>',
        unsafe_allow_html=True,
    )


def _render_jump_to_graph():
    """Link down to this sentence's graph, for when the triplets run long.

    Counterpart of _render_back_to_top, and a link for the same reason: an
    anchor scrolls for free where st.button would rerun the whole script to do
    it. Drawn only when there is a graph to jump to — a link to an anchor that
    was never emitted silently does nothing, which reads as the page being
    broken.
    """
    st.markdown(
        f'<div style="text-align:right;margin:2px 0 8px 0">'
        f'<a href="#{_GRAPH_ANCHOR}" style="text-decoration:none;font-size:12px;'
        f'color:#5c6bc0;border:1px solid #c5cae9;border-radius:6px;'
        f'padding:3px 10px;background:#eef1ff">↓ Jump to graph</a></div>',
        unsafe_allow_html=True,
    )


def _render_graph(cur_key: Tuple, rels: List[Dict], text: str = "",
                  spans: List[Dict] | None = None,
                  hints: List[Dict] | None = None):
    """Small read-only picture of the sentence's triplets, under everything else.

    Read-only on purpose: the lists above are where annotation happens, and a
    second editable surface for the same data is two places to keep in step.
    What a graph adds is shape — an entity nothing points at, a chain that
    should have been a star, a relation pointing the wrong way — which is hard
    to see in a list and obvious here. Every edge and node is a link to the
    place that edits it (the triplet's row, the entity's editor), so what is
    spotted here is one click from being fixed.
    """
    if not rels:
        return
    st.divider()
    # Explicit anchor rather than st.subheader(anchor=...) so the heading keeps
    # the #### size the rest of the page's section headings use.
    st.markdown(f'<div id="{_GRAPH_ANCHOR}"></div>', unsafe_allow_html=True)
    st.markdown("#### Graph")
    # The sentence again, so the graph can be read against it without
    # scrolling back up past the triplets. No coref glosses: this copy is for
    # reading the arguments, and the toggle and breakdown live with the first.
    if text:
        if hasattr(st, "html"):
            st.html(_build_entity_html(text, spans or [], hints,
                                       edit_anchors=_triplet_edit_anchors(rels)))
        else:
            st.components.v1.html(_build_entity_html(
                text, spans or [], hints, edit_anchors=_triplet_edit_anchors(rels)),
                                  height=120, scrolling=True)
    try:
        # use_container_width=False so the chart is drawn at the size the DOT
        # asks for. With it on, Streamlit stretches the SVG to the full column
        # whatever the graph contains, which is what made a three-node sentence
        # fill the bottom of the page.
        st.graphviz_chart(_graph_dot(cur_key, rels), use_container_width=False)
    except Exception as exc:                      # pragma: no cover - display only
        st.caption(f"Could not draw the graph: {exc}")


def _render_progress(keys: List[Tuple]):
    """Under the navigation: where the sentence sits in its document and how
    much of that document is done, how many sentences are confirmed in all,
    with a way back to the first one that is not, then where the last edit was
    made."""
    _render_doc_progress(keys)
    _render_first_unconfirmed(keys)
    _render_last_annotated(keys)


def _render_doc_progress(keys: List[Tuple]):
    """One line and a thin bar: "document 3 of 9 · 12 / 41 confirmed". Per
    document rather than per file, so a session has a visible end."""
    idx = st.session_state.re_sentence_idx
    docs = list(dict.fromkeys(k[0] for k in keys))
    cur_doc = keys[idx][0]
    in_doc = [k for k in keys if k[0] == cur_doc]
    done = sum(_cur_flag(k, "confirmed") for k in in_doc)
    pct = int(round(100 * done / max(1, len(in_doc))))
    colour = "#1D9E75" if done == len(in_doc) else "#5c6bc0"
    st.markdown(
        f'<div style="font-size:12px;color:#888;text-align:center;margin-top:2px">'
        f'document <b>{docs.index(cur_doc) + 1}</b> of {len(docs)} · '
        f'<b>{done}</b> / {len(in_doc)} sentences confirmed in '
        f'{html_mod.escape(str(cur_doc))}</div>'
        f'<div style="height:4px;background:#e3e6f3;border-radius:2px;'
        f'margin:3px 0 6px 0"><div style="width:{pct}%;height:4px;'
        f'background:{colour};border-radius:2px"></div></div>',
        unsafe_allow_html=True,
    )


def _render_first_unconfirmed(keys: List[Tuple]):
    n_conf = sum(_cur_flag(k, "confirmed") for k in keys)
    n_unc = sum(_cur_flag(k, "uncertain") for k in keys)
    pos = _first_unconfirmed(keys)
    summary = f"Confirmed: <b>{n_conf}</b> / {len(keys)}"
    if n_unc:
        summary += f" · ⚑ uncertain: <b>{n_unc}</b>"
    # Autosave is silent; the stamp is what tells the annotator the work is on
    # disk.
    if st.session_state.get("re_saved_at"):
        summary += (f' · <span style="color:#1D9E75">saved '
                    f'{st.session_state["re_saved_at"]}</span>')
    if pos is None:
        st.markdown(f'<div style="text-align:center;font-size:12px;'
                    f'color:#1D9E75">{summary} — all sentences confirmed</div>',
                    unsafe_allow_html=True)
        return
    if pos == st.session_state.re_sentence_idx:
        st.markdown(f'<div style="text-align:center;font-size:12px;color:#888">'
                    f'{summary} — this is the first unconfirmed sentence</div>',
                    unsafe_allow_html=True)
        return
    first = keys[pos]
    c_txt, c_btn = st.columns([5, 2])
    with c_txt:
        st.markdown(
            f'<div style="text-align:right;font-size:12px;color:#888;'
            f'padding-top:8px">{summary} — first unconfirmed: '
            f'<b>{html_mod.escape(str(first[0]))} · sentence {first[1]}</b></div>',
            unsafe_allow_html=True,
        )
    with c_btn:
        if st.button("⏮ Go to first unconfirmed", key="re_goto_unconfirmed"):
            _goto_sentence(pos)
            st.rerun()


def _render_last_annotated(keys: List[Tuple]):
    """Where the last edit was made, with a button back there when the
    annotator is looking at another sentence."""
    last = st.session_state.get("re_last_key")
    if last not in keys:
        return
    pos = keys.index(last)
    if pos == st.session_state.re_sentence_idx:
        st.markdown(
            '<div style="text-align:center;font-size:12px;color:#1D9E75">'
            '● You annotated this sentence last</div>',
            unsafe_allow_html=True,
        )
        return
    c_txt, c_btn = st.columns([5, 2])
    with c_txt:
        st.markdown(
            f'<div style="text-align:right;font-size:12px;color:#888;'
            f'padding-top:8px">Last annotated: '
            f'<b>{html_mod.escape(str(last[0]))} · sentence {last[1]}</b></div>',
            unsafe_allow_html=True,
        )
    with c_btn:
        # No number on the button: the header names a sentence by its index
        # within the document (from 0), the counter and 'Jump to' by its
        # position in the file (from 1), and a third number would match one
        # of them and contradict the other.
        if st.button("↪ Go to last annotated", key="re_goto_last"):
            _goto_sentence(pos)
            st.rerun()


def _render_status_badges(cur_key: Tuple, n_notes: int = 0):
    """Next to the sentence header, so the state is visible without scrolling
    to the Confirm button. `n_notes` is how many guideline notes the sentence
    carries, so the hinted condition is visible at a glance."""
    badges = []
    if n_notes:
        badges.append(f'<span style="color:#8d6e00;background:#fff8e1;'
                      f'border:1px solid #f3d29b;border-radius:4px;'
                      f'padding:1px 7px">{_note_icon_html("1.6em")} {n_notes} guideline note'
                      f'{"s" if n_notes > 1 else ""}</span>')
    if _cur_flag(cur_key, "confirmed"):
        badges.append('<span style="color:#1D9E75;background:#e6f6f0;'
                      'border:1px solid #b5e3d2;border-radius:4px;'
                      'padding:1px 7px">✓ Confirmed</span>')
    if _cur_flag(cur_key, "uncertain"):
        badges.append('<span style="color:#b26a00;background:#fff4e0;'
                      'border:1px solid #f3d29b;border-radius:4px;'
                      'padding:1px 7px">⚑ Uncertain</span>')
    if badges:
        st.markdown('<div style="font-size:12px;display:flex;gap:6px;'
                    'margin:-6px 0 6px 0">' + "".join(badges) + '</div>',
                    unsafe_allow_html=True)


def _render_sentence_uncertain(model: Dict, keys: List[Tuple], cur_key: Tuple):
    current = _cur_flag(cur_key, "uncertain")
    checked = st.checkbox(
        "⚑ I am uncertain about this sentence",
        value=current,
        key=f"re_unc_sent_{cur_key}_{_session_gen()}",
        help="Flags the sentence for a second look. Independent of Confirm: "
             "a sentence can be finished and still doubtful.",
    )
    if checked != current:
        _set_flag(cur_key, "uncertain", checked)
        _maybe_autosave_re(model, keys)
        st.rerun()


def _next_unconfirmed(keys: List[Tuple], after: int) -> int | None:
    """The first unconfirmed sentence after position `after`; failing that the
    first unconfirmed one anywhere (so a sentence skipped earlier comes back
    once the end is reached); None when everything is confirmed."""
    n = len(keys)
    for step in range(1, n):
        k = (after + step) % n
        if not _cur_flag(keys[k], "confirmed"):
            return k
    return None


def _render_confirm(model: Dict, keys: List[Tuple], cur_key: Tuple):
    """At the foot of the sentence, where the annotator ends up once done.
    Confirming does not lock anything: the sentence stays editable, and
    'Undo' takes the confirmation back. The main button moves on to the next
    unconfirmed sentence, so finishing a sentence is one click (or Alt+Enter)
    rather than a click and a scroll back up to 'Next'."""
    st.divider()
    if _cur_flag(cur_key, "confirmed"):
        c_txt, c_btn = st.columns([5, 2])
        with c_txt:
            st.markdown('<div style="color:#1D9E75;padding-top:6px">'
                        '✓ You confirmed this sentence.</div>',
                        unsafe_allow_html=True)
        with c_btn:
            if st.button("Undo confirm", key=f"re_unconfirm_{cur_key}"):
                _set_flag(cur_key, "confirmed", False)
                _maybe_autosave_re(model, keys)
                st.rerun()
        return
    c_next, c_stay = st.columns([3, 2])
    with c_next:
        if st.button("✓ Confirm & next", type="primary",
                     key=f"re_confirm_next_{cur_key}", width="stretch",
                     shortcut=SHORTCUT_CONFIRM_NEXT,
                     help="Mark this sentence as done and open the next "
                          f"unconfirmed one ({SHORTCUT_CONFIRM_NEXT})."):
            _set_flag(cur_key, "confirmed", True)
            _maybe_autosave_re(model, keys)
            nxt = _next_unconfirmed(keys, st.session_state.re_sentence_idx)
            if nxt is None:
                st.toast("All sentences are confirmed.")
            else:
                _goto_sentence(nxt)
            st.rerun()
    with c_stay:
        if st.button("✓ Confirm, stay here",
                     key=f"re_confirm_{cur_key}", width="stretch",
                     help="Mark this sentence as done without leaving it. "
                          "'Go to first unconfirmed' skips it from now on."):
            _set_flag(cur_key, "confirmed", True)
            _maybe_autosave_re(model, keys)
            st.rerun()


def _render_sentence_comment(model: Dict, keys: List[Tuple], cur_key: Tuple):
    """A free-text note about the sentence as a whole.

    Separate from a relation's "note", which is about one triplet: this is for
    what an annotator wants to say about the sentence itself — that it is
    ambiguous, off-topic, mis-segmented, or needs a second opinion.

    The widget key carries the sentence key so moving between sentences remounts
    it rather than carrying one sentence's text onto the next. Saved on change
    through the same autosave path as everything else, so a comment is never the
    one thing lost when a session ends.
    """
    current = _cur_comment(cur_key)
    typed = st.text_area(
        "Comment on this sentence (optional)",
        value=current,
        key=f"re_comment_{cur_key}",
        height=68,
        placeholder="Anything about the sentence as a whole…",
    )
    if typed != current:
        st.session_state.setdefault("re_comments", {})[cur_key] = typed
        _maybe_autosave_re(model, keys)


def _render_entity_editor(model: Dict, keys: List[Tuple], cur_key: Tuple,
                          text: str, username: str, always_edit: bool = False,
                          hide_uids: set | None = None):
    """The 'Entities' block: index of the sentence's working entities and,
    with edit mode on, an inline editor per entity plus a form to add a missing
    one. Edit mode is off by default and session-wide (not per sentence), so
    annotators who only link relations keep a compact, read-only index.

    `always_edit` pins it on for triplet mode, where every entity on screen is a
    model proposal rather than a human annotation: there is no read-only reading
    of that job, so the toggle would only ever be a step between opening the
    sentence and being able to correct it.

    `hide_uids` leaves those entities out of the list (triplet mode: the ones
    a triplet box already edits). They keep their E-numbers, which the
    argument pickers use."""
    spans = _cur_spans(cur_key)
    hide_uids = hide_uids or set()

    h_left, h_right = st.columns([2, 1])
    with h_left:
        st.markdown("#### Entities")
    with h_right:
        if always_edit:
            edit_mode = True
            st.caption("✎ Editing — model output")
        else:
            edit_mode = st.toggle(
                "✎ Edit mode", key="re_ent_edit_mode",
                help="Off: compact read-only list. On: fix a wrong type, boundary "
                     "or concept, delete an entity, or add a missing one.",
            )

    if not edit_mode:
        # Nothing can be saved from here, so drop a pending save flag rather
        # than flashing "✓ saved" whenever edit mode comes back on.
        st.session_state.pop("re_just_saved_ent", None)
        if not spans:
            st.caption("No entities on this sentence — switch on edit mode to "
                       "add one.")
        else:
            st.markdown(
                '<div style="line-height:1.5;padding:2px 0">'
                + "".join(_entity_chip_compact_html(i, sp, text)
                          for i, sp in enumerate(spans))
                + "</div>",
                unsafe_allow_html=True,
            )
        return

    if hide_uids:
        st.caption("Entities used in a triplet are edited in that triplet's "
                   "box: click the span in the sentence to get there.")
    else:
        st.caption("Entities come from the uploaded entity annotation — fix a "
                   "wrong type or boundary here, or add one that is missing, "
                   "before linking them below.")

    if not spans:
        st.info("No entities on this sentence — add one below.")
    elif all((sp.get("uid") or str(i)) in hide_uids for i, sp in enumerate(spans)):
        st.caption("Every entity on this sentence is used in a triplet.")

    for i, sp in enumerate(spans):
        uid = sp.get("uid") or str(i)
        if uid in hide_uids:
            continue
        row_l, row_r = st.columns([6, 1])
        with row_l:
            st.markdown(
                f'<div style="padding:2px 0">{_entity_chip_html(i, sp, text)}</div>',
                unsafe_allow_html=True,
            )
        with row_r:
            if st.session_state.get("re_just_saved_ent") == uid:
                st.markdown(
                    '<span style="color:#1D9E75;font-size:12px">✓ saved</span>',
                    unsafe_allow_html=True,
                )
                del st.session_state["re_just_saved_ent"]

        with st.expander(f"✎ Edit E{i+1}", expanded=False):
            # Where a click on this entity in the sentence lands.
            st.markdown(f'<div id="eedit-{html_mod.escape(str(uid))}" '
                        f'class="re-eedit"></div>', unsafe_allow_html=True)
            # The entity's state is part of the key, so an edit made in a
            # triplet box remounts this editor on it (see _entity_state_sig).
            key_root = f"re_ent_{uid}_{_entity_state_sig(sp)}"
            new_type = _entity_type_picker(sp.get("type", ""), key_root)

            virtual = st.checkbox(
                "Virtual entity (text not literally in the sentence)",
                value=_is_virtual(sp), key=f"{key_root}_virtual",
                help="Untick to anchor this entity to sentence offsets — the "
                     "uploaded files contain entities whose offsets went "
                     "missing even though their text is in the sentence.",
            )
            if virtual:
                new_text = st.text_input(
                    "Entity text (virtual — not tied to sentence offsets)",
                    value=sp.get("text", ""), key=f"{key_root}_vtext",
                ).strip()
                new_a, new_b = -1, -1
                offsets_ok = bool(new_text)
                if not new_text:
                    st.warning("A virtual entity needs some text.")
            else:
                new_a, new_b, new_text, offsets_ok = _span_words_inputs(
                    text, sp, key_root)

            new_concept = st.text_input(
                "Concept text (optional — the normalised concept this entity "
                "stands for)",
                value=sp.get("concept_text", "") or "",
                key=f"{key_root}_concept",
            ).strip()

            updates = {
                "type": new_type,
                "start_char": new_a,
                "end_char": new_b,
                "text": new_text,
            }
            if new_concept:
                updates["concept_text"] = new_concept
            if virtual:
                updates["virtual"] = True
            changed = (
                new_type != sp.get("type", "")
                or int(new_a) != _off(sp, "start_char")
                or int(new_b) != _off(sp, "end_char")
                or new_text != sp.get("text", "")
                or new_concept != (sp.get("concept_text", "") or "")
                or bool(sp.get("virtual")) != virtual
            )

            used = _dependent_rel_uids(cur_key, ENTITY_KIND, uid)
            can_save = bool(changed and offsets_ok and new_type)
            c_save, c_del = st.columns([1, 1])
            with c_save:
                # `can_save` is re-checked here, not just on the button: an
                # invalid edit must never be written even if the click gets
                # through.
                if st.button(
                    "Save changes", type="primary",
                    disabled=not can_save,
                    key=f"{key_root}_save",
                ) and can_save:
                    # Snapshot first: clearing concept_text below must not
                    # erase it from the record of what the file had.
                    _snapshot_original(sp)
                    if not new_concept:
                        sp.pop("concept_text", None)
                    if not virtual:
                        sp.pop("virtual", None)
                    sp.update(updates)
                    sp["edited_by"] = username
                    _remember_entity_type(new_type)
                    _maybe_autosave_re(model, keys)
                    st.session_state["re_just_saved_ent"] = uid
                    st.rerun()
            with c_del:
                confirm = True
                if used:
                    # Includes the hyper-relations stacked on top of those
                    # relations, which would otherwise dangle.
                    st.caption(f"⚠️ used in {len(used)} relation(s)")
                    confirm = st.checkbox(
                        f"also delete {len(used)} relation(s)",
                        key=f"{key_root}_delconf",
                    )
                if st.button("🗑 Delete entity", disabled=not confirm,
                             key=f"{key_root}_del") and confirm:
                    st.session_state.ent_gold[cur_key] = [
                        s for s in spans if s.get("uid") != uid
                    ]
                    if used:
                        st.session_state.rel_gold[cur_key] = [
                            r for r in st.session_state.rel_gold.get(cur_key, [])
                            if r.get("uid") not in used
                        ]
                        _bump_rel_ver(cur_key)
                    _bump_ent_ver(cur_key)
                    _maybe_autosave_re(model, keys)
                    st.rerun()

    # ---- add a missing entity ---------------------------------------
    add_vers = st.session_state.setdefault("re_ent_add_ver", {})
    ver = add_vers.get(cur_key, 0)
    key_root = f"re_ent_add_{cur_key}_{_session_gen()}_{ver}"

    with st.expander("➕ Add entity", expanded=False):
        new_type = _entity_type_picker("", key_root, require_choice=True)
        virtual = st.checkbox(
            "Virtual entity (text not literally in the sentence)",
            key=f"{key_root}_virtual",
            help="Use when the entity has to be reconstructed, e.g. "
                 "'native and invasive species' → add 'invasive species' as a "
                 "virtual entity. Stored with start_char/end_char = -1.",
        )

        chosen = None
        new_text = ""
        if virtual:
            new_text = st.text_input("Entity text (virtual)",
                                     key=f"{key_root}_vtext").strip()
            if new_text:
                chosen = {"start": -1, "end": -1}
        else:
            query = st.text_input(
                "Exact text to add (case-sensitive substring of the sentence)",
                key=f"{key_root}_q",
            )
            matches = _find_occurrences_re(text, query) if query else []
            if matches:
                pick = st.selectbox(
                    "Choose occurrence (shows local context)",
                    options=list(range(len(matches))),
                    format_func=lambda k: matches[k]["preview"],
                    key=f"{key_root}_pick",
                )
                chosen = matches[pick]
                new_text = text[chosen["start"]:chosen["end"]]
                st.markdown(
                    _offset_preview_html(text, chosen["start"], chosen["end"]),
                    unsafe_allow_html=True,
                )
            elif query:
                st.warning("No match in this sentence. Fix the text, or tick "
                           "'Virtual entity' to add it anyway.")

        new_concept = st.text_input("Concept text (optional)",
                                    key=f"{key_root}_concept").strip()

        duplicate = None
        if chosen and not virtual:
            for i, sp in enumerate(spans):
                if (_off(sp, "start_char", -2) == int(chosen["start"])
                        and _off(sp, "end_char", -2) == int(chosen["end"])
                        and sp.get("type") == new_type):
                    duplicate = i
                    break
        if duplicate is not None:
            st.warning(f"Identical entity already exists as E{duplicate + 1}.")

        can_add = bool(chosen and new_type and new_text and duplicate is None)
        if st.button(
            "＋ Add entity", type="primary", disabled=not can_add,
            key=f"{key_root}_btn",
        ) and can_add:
            new_span = {
                "start_char": int(chosen["start"]),
                "end_char": int(chosen["end"]),
                "type": new_type,
                "text": new_text,
                "uid": _uid(),
                "added_by": username,
            }
            if virtual:
                new_span["virtual"] = True
            if new_concept:
                new_span["concept_text"] = new_concept
            st.session_state.ent_gold.setdefault(cur_key, []).append(new_span)
            # Keep the index in reading order so E-numbers stay predictable;
            # virtual entities (offset -1) collect at the front.
            st.session_state.ent_gold[cur_key].sort(
                key=lambda s: (_off(s, "start_char"), _off(s, "end_char"))
            )
            _remember_entity_type(new_type)
            _bump_ent_ver(cur_key)
            add_vers[cur_key] = ver + 1      # remount → clears the form
            _maybe_autosave_re(model, keys)
            st.rerun()


# ------------------------------------------------------------------ #
#  Main page renderer                                                 #
# ------------------------------------------------------------------ #

class _LocalInputFile:
    """A file from RE_INPUT_DIR, with the two things the page reads from an
    uploaded file: its name and its bytes."""

    def __init__(self, path: str):
        self.path = path
        self.name = os.path.basename(path)

    def read(self) -> bytes:
        with open(self.path, "rb") as f:
            return f.read()


def _list_input_files(folder: str) -> List[str]:
    try:
        return sorted(f for f in os.listdir(folder)
                      if f.lower().endswith(".json") and not f.startswith("."))
    except OSError:
        return []


def _files_named_after(files: List[str], username: str) -> List[str]:
    """The files whose name carries the username as a whole token
    ("mobiko_a1.json" for a1, but not "mobiko_a10.json")."""
    if not username:
        return []
    pat = re_mod.compile(r"(^|[_\-. ])" + re_mod.escape(username) + r"([_\-. ]|$)",
                         re_mod.IGNORECASE)
    return [f for f in files if pat.search(f)]


def _pick_input_file(username: str, triplet_mode: bool):
    """The file to annotate: one of the server's input files when there are
    any (the annotator's own preselected), else an upload. Returns an object
    with .name and .read(), or None while nothing is chosen."""
    label = ("Upload JSON file with the model's entities and relations"
             if triplet_mode else "Upload JSON file with pre-labelled entities")
    files = _list_input_files(RE_INPUT_DIR)
    if not files:
        return st.file_uploader(label, type=["json"])
    none = "— choose a file —"
    options = [none] + files
    mine = _files_named_after(files, username)
    default = options.index(mine[0]) if len(mine) == 1 else 0
    choice = st.selectbox(
        "Your annotation file", options, index=default, key="re_input_pick",
        help="The files prepared for this round, on the server. Yours is "
             "preselected when its name carries your username.",
    )
    with st.expander("… or upload a file", expanded=False):
        up = st.file_uploader(label, type=["json"], key="re_input_upload")
    if up is not None:
        return up
    if choice != none:
        return _LocalInputFile(os.path.join(RE_INPUT_DIR, choice))
    return None


def _render_legacy_import(model: Dict, keys: List[Tuple]):
    """Autosaves used to be written straight into '<file>_relation/', before
    they were nested per annotator. Offer to pull such a file in when this
    annotator has nothing of their own yet — but only on request, since work
    from before the per-annotator folders cannot be attributed to anyone."""
    save_dir = st.session_state.get("re_upload_dir")
    if not save_dir:
        return
    # Importing replaces the working state, so stop offering it the moment
    # there is work of this session to lose.
    if any(st.session_state.get("rel_gold", {}).values()) or any(
        sp.get("added_by") or sp.get("edited_by")
        for spans in st.session_state.get("ent_gold", {}).values()
        for sp in spans
    ):
        return
    legacy = _re_unmerged_snapshots(os.path.dirname(save_dir))
    if not legacy:
        return

    st.info(f"Nothing saved under your username for this file yet, but "
            f"{len(legacy)} annotation session(s) from before per-annotator "
            f"folders existed are in `{os.path.dirname(save_dir)}`. They may "
            f"be another annotator's work.")
    if st.button("↩ Merge them in and continue from there",
                 key="re_legacy_import"):
        try:
            stats = _restore_re_progress(model, keys, legacy)
        except Exception as exc:
            st.error(f"Could not read {os.path.dirname(save_dir)}: {exc}")
            return
        # The entity and relation lists just changed under the widgets that
        # offer them as options.
        for key in keys:
            _bump_ent_ver(key)
            _bump_rel_ver(key)
        st.session_state.re_session_gen = _session_gen() + 1
        st.session_state.re_resume_note = _resume_summary(stats)
        st.session_state.re_resume_stats = stats
        # Those runs are now inside this one, so they are not merged again.
        st.session_state.re_run_parents = stats["sources"]
        _maybe_autosave_re(model, keys, touched=False)   # now under this annotator's name
        st.rerun()


def render_relation_page(_unused_model: Dict = None, triplet_mode: bool = False):
    """
    Self-contained relation annotation page with its own file uploader.
    Accepts an optional _unused_model for backwards-compatibility with the
    integration call site, but ignores it — RE files are JSON, not JSONL.

    `triplet_mode` reviews a model's output instead of annotating from scratch.
    Three differences, everything else identical:
      * the sentence's triplets are seeded from the file's "relations" key, so
        "Current relations" opens already populated with what the model found;
      * entity edit mode is pinned on, because every span shown is a proposal;
      * work is saved under a "_triplet" directory rather than "_relation", so
        reviewing a file cannot overwrite relation annotation of the same file.
    """
    st.markdown("### Annotator")
    # The username lives in the URL too (?user=…), so a bookmarked link reopens
    # the annotator's own work without typing.
    remembered = st.session_state.get("re_username", "")
    if not remembered:
        try:
            remembered = str(st.query_params.get("user", "") or "").strip()
        except Exception:
            remembered = ""
    username = st.text_input(
        "Your username (keeps your saved annotations separate from other "
        "annotators working on the same file)",
        value=remembered,
        key="re_username_input",
    ).strip()
    if not username:
        st.info("Enter your username above to start annotating.")
        return
    st.session_state["re_username"] = username
    try:
        if st.query_params.get("user") != username:
            st.query_params["user"] = username
    except Exception:
        pass

    st.markdown("### Input (triplet review)" if triplet_mode
                else "### Input (relation annotation)")
    re_file = _pick_input_file(username, triplet_mode)

    if re_file is None:
        st.info("Choose or upload a JSON file to start reviewing triplets."
                if triplet_mode else
                "Choose or upload a JSON file to start annotating relations.")
        return

    # Re-parse only when a new file is uploaded
    if st.session_state.get("re_upload_name") != re_file.name:
        try:
            model = load_json_grouped(re_file)
        except Exception as exc:
            st.error(f"Could not parse JSON: {exc}")
            return
        st.session_state.re_model = model
        st.session_state.re_upload_name = re_file.name
        # Reseed the type inventory from the new file; the working entity and
        # relation state is (re)built by the annotator+file block below, which
        # always triggers too because its pair contains the file name.
        st.session_state.re_entity_types = _collect_entity_types(model)
        # Whether coref glosses exist is a property of the file, so re-probe it
        # instead of carrying the previous file's answer over.
        st.session_state.pop("re_coref_in_file", None)
        # Fresh run ID for this file
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        st.session_state.re_run_id = f"{ts}-{uuid.uuid4().hex[:6]}"
        st.session_state.re_upload_dir_username = None  # force dir (re)computation below

    # (Re)compute the save directory whenever the file or the username
    # changes — nested under the annotator's username so two people
    # annotating the SAME uploaded file get separate autosave/latest files
    # instead of overwriting each other's "re_latest.jsonl".
    if st.session_state.get("re_upload_dir_username") != username:
        upload_dir = os.path.join(
            RE_SAVE_DIR,
            _safe_dirname_re(re_file.name) + ("_triplet" if triplet_mode else "_relation"),
            _safe_dirname_re(username),
        )
        os.makedirs(upload_dir, exist_ok=True)
        st.session_state.re_upload_dir = upload_dir
        st.session_state.re_upload_dir_username = username

    model = st.session_state.get("re_model")
    if not model:
        st.error("File loaded but no sentences found.")
        return

    keys = _ordered_keys(model)

    # ---- resume this annotator's earlier work on this file -----------
    # Keyed on (file, annotator): whichever of the two changes, the working
    # state is rebuilt from that pair's own snapshots, so nothing carries over
    # from the previous pair and nothing is lost — the pair being left behind
    # was autosaved on every change it made.
    load_pair = (re_file.name, username)
    if st.session_state.get("re_loaded_pair") != load_pair:
        st.session_state.re_loaded_pair = load_pair
        st.session_state.rel_gold = {}
        st.session_state.re_rel_seeded = set()
        st.session_state.ent_gold = {}
        st.session_state.re_comments = {}
        for flag in SENTENCE_FLAGS:
            st.session_state[f"re_{flag}"] = {}
        st.session_state.re_ent_ver = {}
        st.session_state.re_rel_ver = {}
        # Namespaces the add-form widget keys, so a half-filled form from the
        # previous file or annotator cannot reappear in this one.
        st.session_state.re_session_gen = st.session_state.get("re_session_gen", 0) + 1
        st.session_state.pop("re_resume_note", None)
        st.session_state.pop("re_resume_stats", None)
        st.session_state.pop("re_resume_toasted", None)
        st.session_state.re_run_parents = []
        st.session_state.pop("re_last_key", None)
        _goto_sentence(0)   # also remounts 'Jump to', whose max is now this file's
        # Reopen where the annotator stopped rather than on sentence 1.
        last = _last_annotated_from_index(
            st.session_state.get("re_upload_dir"), keys)
        if last is not None:
            st.session_state.re_last_key = last
            _goto_sentence(keys.index(last))

        # Every session whose work is not already inside a newer one, merged
        # oldest first: sessions from before resuming existed each hold only
        # their own relations, so all of them together are "everything
        # annotated so far".
        heads = _re_unmerged_snapshots(st.session_state.get("re_upload_dir"))
        if heads:
            try:
                stats = _restore_re_progress(model, keys, heads)
            except Exception as exc:
                st.warning(f"Could not read your previous annotations from "
                           f"{st.session_state.get('re_upload_dir')}: {exc}")
            else:
                if (stats["relations"] or stats["added"] or stats["edited"]
                        or stats["confirmed"]):
                    st.session_state.re_resume_note = _resume_summary(stats)
                    st.session_state.re_resume_stats = stats
                    # This run now contains those sessions, so the next load
                    # merges this one instead of all of them again — and the
                    # deletions made from here on are not undone by an
                    # ancestor that still lists what was deleted.
                    st.session_state.re_run_parents = stats["sources"]
                    # Consolidate immediately: the merged state becomes this
                    # session's snapshot, while the sessions it came from stay
                    # on disk untouched.
                    _init_ent_state(model, keys)
                    _init_rel_state(keys, model, seed_from_file=triplet_mode)
                    _init_comment_state(model, keys)
                    _maybe_autosave_re(model, keys, touched=False)

    _init_ent_state(model, keys)
    _init_rel_state(keys, model, seed_from_file=triplet_mode)
    _init_comment_state(model, keys)

    if st.session_state.get("re_resume_note"):
        # Said once, as a toast, rather than on every sentence; the details
        # of which sessions were merged are under Export.
        if not st.session_state.get("re_resume_toasted"):
            st.session_state["re_resume_toasted"] = True
            st.toast(f"↩ {st.session_state['re_resume_note']}")
    else:
        _render_legacy_import(model, keys)

    # ---- sentence navigation ----------------------------------------
    if "re_sentence_idx" not in st.session_state:
        st.session_state.re_sentence_idx = 0
    st.session_state.re_sentence_idx = max(
        0, min(st.session_state.re_sentence_idx, len(keys) - 1)
    )

    nav1, nav2, nav3, nav4 = st.columns([1, 4, 2, 1])
    with nav1:
        if st.button("◀", key="re_prev", width="stretch",
                     shortcut=SHORTCUT_PREV,
                     help=f"Previous sentence ({SHORTCUT_PREV})",
                     disabled=st.session_state.re_sentence_idx == 0):
            _goto_sentence(st.session_state.re_sentence_idx - 1)
            st.rerun()
    with nav2:
        idx = st.session_state.re_sentence_idx
        rel_count = len(st.session_state.rel_gold.get(keys[idx], []))
        # "sentence k" is only ever the index within the document (from 0, as
        # in the header and the export); the running number through the file
        # (from 1, what 'Jump to' takes) is called a position, so the two
        # numbers never share a name.
        doc_id, sent_idx = keys[idx]
        st.markdown(
            f"<div style='text-align:center;padding-top:6px'>"
            f"{html_mod.escape(str(doc_id))} · sentence {sent_idx} — "
            f"position {idx + 1} / {len(keys)} in file — "
            f"<b>{rel_count}</b> relation(s) annotated</div>",
            unsafe_allow_html=True,
        )
    with nav3:
        jump = st.number_input(
            "Go to position", min_value=1, max_value=len(keys),
            value=st.session_state.re_sentence_idx + 1,
            step=1, label_visibility="collapsed",
            # A keyed number_input keeps the value the annotator last saw, and
            # `value=` no longer applies to it: with a fixed key it would still
            # report the old sentence after Prev/Next and immediately drag the
            # page back there. The version makes each navigation remount it.
            key=f"re_jump_{st.session_state.get('re_nav_ver', 0)}",
        )
        if jump - 1 != st.session_state.re_sentence_idx:
            _goto_sentence(jump - 1)
            st.rerun()
    with nav4:
        if st.button("▶", key="re_next", width="stretch",
                     shortcut=SHORTCUT_NEXT,
                     help=f"Next sentence ({SHORTCUT_NEXT})",
                     disabled=st.session_state.re_sentence_idx == len(keys) - 1):
            _goto_sentence(st.session_state.re_sentence_idx + 1)
            st.rerun()

    _render_progress(keys)

    idx = st.session_state.re_sentence_idx
    cur_key = keys[idx]
    text = _get_text(model, cur_key)
    spans = _cur_spans(cur_key)
    hints = _get_hints(model, cur_key)
    coref = _get_coref(model, cur_key)
    guide_hints = _get_guideline_hints(model, cur_key)

    # Anchored so the button at the foot of the page can jump back here. The
    # sentence header rather than the very top: what an annotator wants after
    # scrolling through the triplets is the sentence and the navigation, not the
    # uploader above them.
    st.subheader(f"{cur_key[0]} · sentence {cur_key[1]}", anchor=_TOP_ANCHOR)
    _render_status_badges(cur_key, n_notes=len({
        (g.get("rule_id", ""), g.get("rule_text", "")) for g in guide_hints}))

    # Only when the graph will actually be drawn: _render_graph returns early
    # with no triplets, and a link to an anchor that was never emitted does
    # nothing when clicked, which reads as a broken page rather than an empty one.
    if triplet_mode and st.session_state.rel_gold.get(cur_key):
        _render_jump_to_graph()

    # ---- layout -----------------------------------------------------
    # Triplet mode is one column: the entity list is dropped (types are edited
    # beside each argument in the form instead), so everything under the
    # sentence belongs to the triplets.
    if triplet_mode:
        col_left = col_right = contextlib.nullcontext()
    else:
        col_left, col_right = st.columns([3, 2], gap="large")

    # ---- LEFT: sentence + entity index ------------------------------
    # Triplet mode: an entity used in a triplet is edited in that triplet's
    # box, so span clicks go there and the Entities block leaves it out.
    edit_anchors = (_triplet_edit_anchors(st.session_state.rel_gold.get(cur_key, []))
                    if triplet_mode else {})

    with col_left:
        _render_sentence(model, keys, text, spans, hints, coref, idx + 1,
                         guide_hints, edit_anchors)

        if triplet_mode:
            # Collapsed, so the triplets keep the space, but one click away.
            # What only this block can do: add an entity the model missed (the
            # Add-triplets form links existing entities only), and fix or
            # delete one that no triplet box edits. Entities a triplet box
            # edits are left out unless asked for: the virtual flag, the
            # concept text and deleting an entity triplets still use are only
            # here.
            free = [sp for sp in spans if sp.get("uid") not in edit_anchors]
            with st.expander(
                f"✎ Entities in no triplet ({len(free)}) · add a missing entity",
                expanded=False,
            ):
                show_all = st.toggle(
                    "Show the entities used in triplets too",
                    key="re_show_all_entities",
                    help="For the virtual flag, the concept text, or deleting "
                         "an entity together with its triplets.",
                )
                _render_entity_editor(model, keys, cur_key, text, username,
                                      always_edit=True,
                                      hide_uids=(set() if show_all
                                                 else set(edit_anchors)))
        else:
            _render_entity_editor(model, keys, cur_key, text, username)

        if hints:
            st.markdown("#### Mark's relation hints")
            st.caption("Preliminary relation phrases from Mark's annotation — "
                       "pick one below to suggest its label.")
            for i, h in enumerate(hints):
                st.markdown(
                    f'<div style="padding:2px 0"><span style="color:#aaa;font-size:10px;'
                    f'margin-right:6px">R{i+1}</span>'
                    f'<span style="border-bottom:3px dotted #d84315;font-size:12px;'
                    f'margin-right:6px">{html_mod.escape(h.get("text",""))}</span>'
                    f'<span style="font-size:11px;color:#888">→ {html_mod.escape(h.get("label",""))}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # ---- RIGHT: comment + add form + current relations --------------
    with col_right:
        st.markdown("#### Add triplets" if triplet_mode else "#### Add relation")

        if not spans:
            st.warning("No entities on this sentence." if triplet_mode else
                       "No entities — add one on the left before annotating "
                       "relations on this sentence.")
        else:
            # Arguments are picked by (kind, uid), not by position: deleting an
            # entity or a triplet then invalidates the pick instead of silently
            # re-pointing it at whatever shifted into that slot.
            existing_rels = st.session_state.rel_gold.get(cur_key, [])
            span_by_uid = {sp["uid"]: sp for sp in spans}
            arg_options: List[Tuple[str, str]] = (
                [(ENTITY_KIND, sp["uid"]) for sp in spans]
                + [(RELATION_KIND, r["uid"]) for r in existing_rels
                   if r.get("uid")]
            )
            _label_fn = _entity_label_plain if triplet_mode else _entity_label
            arg_labels = {(ENTITY_KIND, sp["uid"]): _label_fn(i, sp)
                          for i, sp in enumerate(spans)}
            arg_labels.update({
                (RELATION_KIND, r["uid"]):
                    f"T{j+1} — ⟨{_triplet_text(cur_key, r)}⟩"
                for j, r in enumerate(existing_rels) if r.get("uid")
            })
            args_ver = _args_ver(cur_key)
            # Every widget of this form carries a version that is bumped once a
            # relation is recorded, so the whole form remounts empty instead of
            # carrying the previous relation's type, property and note over to
            # the next one (same trick as the 'Add entity' form).
            add_vers = st.session_state.setdefault("re_rel_add_ver", {})
            form_ver = add_vers.get(cur_key, 0)
            form_root = f"{cur_key}_{_session_gen()}_{form_ver}"
            if existing_rels:
                st.caption("Arguments can be entities (E…) or triplets already "
                           "annotated on this sentence (T…) — linking two "
                           "triplets records a hyper-relation.")

            with st.container(border=True):
                if triplet_mode:
                    a_col, t_col = st.columns([3, 2])
                    with a_col:
                        e1_ref = st.selectbox(
                            "Source argument (E1)",
                            options=arg_options,
                            format_func=lambda r: arg_labels[r],
                            key=f"re_e1_{form_root}_{args_ver}",
                        )
                    with t_col:
                        _inline_entity_type_editor(model, keys, cur_key, e1_ref,
                                                   f"re_e1_{form_root}", username)
                else:
                    e1_ref = st.selectbox(
                        "Source argument (E1)",
                        options=arg_options,
                        format_func=lambda r: arg_labels[r],
                        key=f"re_e1_{form_root}_{args_ver}",
                    )

                hint_options = ["(none — pick manually)"] + [
                    f'R{i+1} — "{h.get("text","")}" → {h.get("label","")}'
                    for i, h in enumerate(hints)
                ]
                hint_sel = st.selectbox(
                    "Suggest from Mark's relation hint (optional)",
                    options=range(len(hint_options)),
                    format_func=lambda i: hint_options[i],
                    key=f"re_hint_{form_root}",
                ) if hints else 0
                suggested_label = hints[hint_sel - 1]["label"] if hint_sel else None

                # The dropdown is RELATION_TYPES and nothing else.
                rel_options = list(RELATION_TYPES)
                # A hint's label is pre-selected only when the list has it:
                # Mark's hint vocabulary (ASSOCIATIVE, DEPENDENCY, ...) is a
                # different one and must not seed the picker with a label the
                # annotator did not choose.
                default_index = (rel_options.index(suggested_label)
                                 if suggested_label in rel_options else 0)
                rel_type = st.selectbox(
                    "Relation type",
                    options=rel_options,
                    index=default_index,
                    # Key varies with the chosen hint so a new hint pick
                    # refreshes the default, while the user can still
                    # freely override it without the selection resetting.
                    key=f"re_rel_{form_root}_{hint_sel}",
                )
                # Second argument by default: a fresh form should not open on
                # E1 → E1, which is the one combination it rejects.
                _e2_index = 1 if len(arg_options) > 1 else 0
                if triplet_mode:
                    a_col2, t_col2 = st.columns([3, 2])
                    with a_col2:
                        e2_ref = st.selectbox(
                            "Target argument (E2)",
                            options=arg_options,
                            format_func=lambda r: arg_labels[r],
                            index=_e2_index,
                            key=f"re_e2_{form_root}_{args_ver}",
                        )
                    with t_col2:
                        _inline_entity_type_editor(model, keys, cur_key, e2_ref,
                                                   f"re_e2_{form_root}", username)
                else:
                    e2_ref = st.selectbox(
                        "Target argument (E2)",
                        options=arg_options,
                        format_func=lambda r: arg_labels[r],
                        index=_e2_index,
                        key=f"re_e2_{form_root}_{args_ver}",
                    )
                rel_prop, prop_pending = _relation_property_picker(
                    "", f"re_relprop_add_{form_root}",
                )
                note = st.text_input(
                    "Note / reasoning (optional)",
                    key=f"re_note_{form_root}",
                )
                rel_uncertain = st.checkbox(
                    "⚑ I am uncertain about this triplet",
                    key=f"re_unc_add_{form_root}",
                )

                def _snapshot(ref: Tuple[str, str]) -> Dict:
                    """Frozen copy of an argument, so a relation stays readable
                    even if what it points at is later deleted; e1/e2 are
                    re-resolved by uid on render and on export."""
                    kind, uid = ref
                    if kind == RELATION_KIND:
                        inner = _rel_by_uid(cur_key, uid)
                        return copy.deepcopy({
                            "kind": RELATION_KIND, "uid": uid,
                            "relation": (inner or {}).get("relation", ""),
                            "property": (inner or {}).get("property", ""),
                            "text": _triplet_text(cur_key, inner or {}),
                        })
                    return copy.deepcopy(span_by_uid.get(uid, {}))

                same_arg = (e1_ref == e2_ref)
                if same_arg:
                    st.warning("Source and target must be different.")
                if prop_pending:
                    st.warning(f"Type a name for the new relation property, or "
                               f"pick “{_NO_PROPERTY}”.")

                can_add_rel = not (same_arg or prop_pending)
                if st.button(
                    "＋ Add relation",
                    type="primary",
                    disabled=not can_add_rel,
                    key=f"re_add_{cur_key}",
                ) and can_add_rel:
                    _remember_relation_property(rel_prop)
                    new_rel = {
                        "uid": _uid(),
                        "relation": rel_type,
                        "property": rel_prop,
                        "e1_kind": e1_ref[0],
                        "e1_uid": e1_ref[1],
                        "e2_kind": e2_ref[0],
                        "e2_uid": e2_ref[1],
                        "e1": _snapshot(e1_ref),
                        "e2": _snapshot(e2_ref),
                        "note": note.strip(),
                        "annotator": username,
                    }
                    if rel_uncertain:
                        new_rel["uncertain"] = True
                    st.session_state.rel_gold[cur_key].append(new_rel)
                    _bump_rel_ver(cur_key)
                    add_vers[cur_key] = form_ver + 1   # remount → clears the form
                    _maybe_autosave_re(model, keys)
                    st.rerun()

        # ---- current relations list ---------------------------------
        # Collapsible, and open again on every sentence (the key carries the
        # sentence), like the guideline notes; every other box starts closed.
        n_rels = len(st.session_state.rel_gold.get(cur_key, []))
        with st.expander(("Current triplets" if triplet_mode else "Current relations")
                         + f" ({n_rels})", expanded=True,
                         key=f"re_current_rels_open_{st.session_state.get('re_session_gen', 0)}_"
                             f"{_safe_dirname_re(str(cur_key[0]))}_{cur_key[1]}"):
            if triplet_mode:
                st.caption("Seeded with the model's triplets — correct, delete or "
                           "add to them.")
            rels = st.session_state.rel_gold.get(cur_key, [])

            if not rels:
                st.caption("No triplets yet for this sentence." if triplet_mode
                           else "No relations yet for this sentence.")
            else:
                # T-numbers label the triplets so the argument pickers above and
                # this list refer to the same things.
                t_num = {r["uid"]: i + 1 for i, r in enumerate(rels) if r.get("uid")}
                to_delete: List[str] = []
                for j, rel in enumerate(rels):
                    # Resolved from the working entities and triplets, so an entity
                    # edited on the left, or a triplet retyped below, shows its
                    # current state everywhere it is used.
                    e1 = _resolve_endpoint(cur_key, rel, "e1")
                    e2 = _resolve_endpoint(cur_key, rel, "e2")
                    uid = rel.get("uid", str(j))

                    with st.container(border=True):
                        # Display row: T-number, E1 → relation badge → E2, where an
                        # argument may itself be a boxed triplet.
                        header = (
                            f'<span style="color:#5c6bc0;font-size:10px;'
                            f'font-weight:600;margin-right:2px">T{j+1}</span>'
                        )
                        if rel.get("uncertain"):
                            header += (
                                '<span style="font-size:10px;color:#b26a00;'
                                'background:#fff4e0;border:1px solid #f3d29b;'
                                'border-radius:3px;padding:1px 5px;margin-right:2px"'
                                ' title="Flagged as uncertain">⚑ uncertain</span>'
                            )
                        if _is_hyper(rel):
                            header += (
                                '<span style="font-size:10px;color:#3949ab;'
                                'background:#e8eaf6;border:1px solid #c5cae9;'
                                'border-radius:3px;padding:1px 5px;margin-right:2px"'
                                ' title="Hyper-relation: at least one argument is '
                                'itself a triplet">hyper</span>'
                            )
                        # The id is where a click on this triplet in the graph lands.
                        st.markdown(
                            f'<div id="trip-{html_mod.escape(str(uid))}" class="re-trip" '
                            'style="display:flex;align-items:center;gap:6px;'
                            'flex-wrap:wrap;margin-bottom:4px">'
                            + header
                            + _endpoint_html(e1, t_num, show_type=triplet_mode)
                            + '<span style="font-size:12px;color:#888">→</span>'
                            + _relation_badge_html(rel.get("relation", ""))
                            + '<span style="font-size:12px;color:#888">→</span>'
                            + _endpoint_html(e2, t_num, show_type=triplet_mode)
                            + (_property_badge_html(rel["property"])
                               if rel.get("property") else "")
                            + '</div>',
                            unsafe_allow_html=True,
                        )

                        # One line of controls — relation type, uncertain flag,
                        # delete — and the rest (entity types, property) one
                        # click away, so a sentence with seven triplets stays
                        # one screen long.
                        c_type, c_unc, c_del = st.columns([4, 3, 1])
                        with c_type:
                            # RELATION_TYPES, plus this relation's own saved label
                            # when it is an old one (e.g. SUBJECT_OF) — without it
                            # the selectbox falls back to the first option and
                            # silently rewrites the saved label.
                            type_options = list(RELATION_TYPES)
                            if rel["relation"] and rel["relation"] not in type_options:
                                type_options.append(rel["relation"])
                            new_type = st.selectbox(
                                "Relation",
                                options=type_options,
                                index=type_options.index(rel["relation"]),
                                key=f"re_type_{uid}",
                                label_visibility="collapsed",
                            )
                        with c_unc:
                            was_uncertain = bool(rel.get("uncertain"))
                            now_uncertain = st.checkbox(
                                "⚑ uncertain",
                                value=was_uncertain,
                                key=f"re_unc_{uid}_{_session_gen()}",
                                help="I am uncertain about this triplet.",
                            )
                            # Show "✓ saved" for exactly one render cycle after a change
                            if st.session_state.get("re_just_saved") == uid:
                                st.markdown(
                                    '<span style="color:#1D9E75;font-size:12px">✓ saved</span>',
                                    unsafe_allow_html=True,
                                )
                                del st.session_state["re_just_saved"]
                        with c_del:
                            # A triplet used as an argument cannot go on its own:
                            # the hyper-relations above it would dangle.
                            dependents = _dependent_rel_uids(cur_key, RELATION_KIND, uid)
                            ok_to_delete = True
                            if dependents:
                                ok_to_delete = st.checkbox(
                                    f"+{len(dependents)} built on it",
                                    key=f"re_del_conf_{uid}",
                                    help="This triplet is an argument of "
                                         f"{len(dependents)} other relation(s); "
                                         "deleting it deletes those too.",
                                )
                            if st.button("🗑", key=f"re_del_{uid}", width="stretch",
                                         help="Delete this triplet",
                                         disabled=not ok_to_delete) and ok_to_delete:
                                to_delete.extend([uid] + dependents)

                        with st.expander("✎ Edit E1 / E2 (type, span) · relation property"
                                         if triplet_mode else "✎ Relation property",
                                         expanded=False):
                            # The arguments' types and spans, editable on the
                            # triplet itself; both edit the entity, so every
                            # triplet using it follows. Skipped on a
                            # hyper-relation: its arguments are triplets, which
                            # have no type or span, so the row would be dead
                            # controls.
                            if triplet_mode and not _is_hyper(rel):
                                t1_col, t2_col = st.columns(2)
                                with t1_col:
                                    # Where a click on this entity in the
                                    # sentence or the graph lands.
                                    st.markdown(f'<div id="tedit-{html_mod.escape(str(uid))}-e1" '
                                                f'class="re-eedit"></div>',
                                                unsafe_allow_html=True)
                                    _inline_entity_type_editor(
                                        model, keys, cur_key, _endpoint_ref(rel, "e1"),
                                        f"re_cur_e1_{uid}", username,
                                        label="E1 entity type")
                                    _inline_entity_span_editor(
                                        model, keys, cur_key, _endpoint_ref(rel, "e1"),
                                        f"re_cur_e1_{uid}", username, text,
                                        side_label="E1", rel_uid=uid)
                                with t2_col:
                                    st.markdown(f'<div id="tedit-{html_mod.escape(str(uid))}-e2" '
                                                f'class="re-eedit"></div>',
                                                unsafe_allow_html=True)
                                    _inline_entity_type_editor(
                                        model, keys, cur_key, _endpoint_ref(rel, "e2"),
                                        f"re_cur_e2_{uid}", username,
                                        label="E2 entity type")
                                    _inline_entity_span_editor(
                                        model, keys, cur_key, _endpoint_ref(rel, "e2"),
                                        f"re_cur_e2_{uid}", username, text,
                                        side_label="E2", rel_uid=uid)

                            cur_prop = rel.get("property", "")
                            # The stored value is part of the widget key so that saving
                            # a custom property remounts the picker on the now-known
                            # option instead of leaving it parked on "Custom".
                            new_prop, prop_pending = _relation_property_picker(
                                cur_prop, f"re_relprop_{uid}_{cur_prop or 'none'}",
                                label="Relation property",
                            )

                        # Detect change → persist + flag → rerun to show indicator
                        updates = {}
                        if new_type != rel["relation"]:
                            updates["relation"] = new_type
                        if not prop_pending and new_prop != cur_prop:
                            updates["property"] = new_prop
                        if updates:
                            st.session_state.rel_gold[cur_key][j].update(updates)
                            _remember_relation_property(updates.get("property", ""))
                            _maybe_autosave_re(model, keys)
                            st.session_state["re_just_saved"] = uid
                            st.rerun()

                        if now_uncertain != was_uncertain:
                            # Absent rather than false when cleared, so the export
                            # only carries the key on triplets that use it.
                            if now_uncertain:
                                st.session_state.rel_gold[cur_key][j]["uncertain"] = True
                            else:
                                st.session_state.rel_gold[cur_key][j].pop("uncertain", None)
                            _maybe_autosave_re(model, keys)
                            st.rerun()

                        if rel.get("note"):
                            st.caption(f'📝 {rel["note"]}')

                if to_delete:
                    st.session_state.rel_gold[cur_key] = [
                        r for r in rels if r.get("uid") not in to_delete
                    ]
                    _bump_rel_ver(cur_key)
                    _maybe_autosave_re(model, keys)
                    st.rerun()

    # ---- graph of this sentence -------------------------------------
    # Triplet mode only, and outside the column context so it gets the full
    # width under everything else. Relation mode is annotation from scratch,
    # where the picture would be of work in progress rather than of something
    # to review.
    if triplet_mode:
        _render_graph(cur_key, st.session_state.rel_gold.get(cur_key, []),
                      text, _cur_spans(cur_key), hints)

    # The sentence-level verdicts sit where the annotator ends up: next to
    # Confirm, after the triplets, not above the form.
    st.divider()
    _render_sentence_uncertain(model, keys, cur_key)
    _render_sentence_comment(model, keys, cur_key)
    _render_confirm(model, keys, cur_key)
    _render_back_to_top()

    # ---- Export -----------------------------------------------------
    st.divider()
    st.subheader("Export")

    total_rels = sum(len(v) for v in st.session_state.rel_gold.values())
    sents_with_rels = sum(1 for v in st.session_state.rel_gold.values() if v)
    hyper = sum(1 for v in st.session_state.rel_gold.values()
                for r in v if _is_hyper(r))
    with_prop = sum(1 for v in st.session_state.rel_gold.values()
                    for r in v if r.get("property"))
    st.caption(
        f"{total_rels} relation(s) across {sents_with_rels} / {len(keys)} "
        f"sentences" + (f", {hyper} of them hyper-relations" if hyper else "")
        + (f", {with_prop} with a property" if with_prop else "") + "."
    )

    all_spans = [sp for v in st.session_state.get("ent_gold", {}).values() for sp in v]
    ent_added = sum(1 for sp in all_spans if sp.get("added_by"))
    ent_edited = sum(1 for sp in all_spans if sp.get("edited_by"))
    if ent_added or ent_edited:
        st.caption(
            f"Entities: {ent_added} added, {ent_edited} edited — exported in "
            f"each sentence's 'spans'."
        )

    run_path, latest_path = _re_current_paths()
    if run_path and latest_path:
        st.caption(f"Autosave: session file → {run_path}")
        st.caption(f"Latest snapshot → {latest_path}")
    else:
        st.caption("Autosave: waiting for an uploaded JSON file.")
    _render_resume_details(st.session_state.get("re_resume_stats", {}))

    jsonl_out = export_relations_jsonl(model, keys)
    st.download_button(
        "Download relations JSONL",
        data=jsonl_out.encode("utf-8"),
        file_name=f"relations_annotated_{_safe_dirname_re(username)}.jsonl",
        mime="application/jsonl",
    )
