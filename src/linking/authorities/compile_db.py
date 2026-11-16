"""
Compile authority snapshots into the SQLite artifacts the pipeline reads.

This is the build-machine half of the split. Collaborators never run it: they
download the .sqlite files it produces and match against those, offline.

Why SQLite, and why FTS5
------------------------
FTS5 ships BM25 inside SQLite, and ``sqlite3`` is in the standard library. That
one choice removes faiss, a separate BM25 implementation and any search server
from the required path, so Tier A needs no GPU, no service and no extra install.

Why one artifact per group rather than one file
-----------------------------------------------
Forced by size, and confirmed by measurement. The four ontologies together are
69 MB; GBIF's backbone is 7.7M names and GeoNames 13.5M places, and one file
holding all three lands near 4 GB. Because each entity type routes to exactly
one group, a collaborator who never grounds SPATIAL_ENTITY has no use for
GeoNames. So the ontologies are required and the other two are opt-in.

Three things the schema is deliberate about
-------------------------------------------
**Synonym scope is preserved, never flattened.** OBO distinguishes
``hasExactSynonym`` from ``hasBroadSynonym`` / ``hasNarrowSynonym`` /
``hasRelatedSynonym``. Collapsing them into "alias" is the hypernym merge this
design exists to prevent: a BROAD synonym names a concept the term is *subsumed
by*, not equal to. ``alias.scope`` is recorded so the matcher can require
label-or-exact for a confident link and treat looser scopes as candidates only.

**Source comes from each term's own URI, not the file it arrived in.** ENVO
inlines imported terms from CHEBI, PATO, UBERON and others. Labelling those
"envo" would misattribute provenance and double-load PATO. A term native to its
own file wins (INSERT OR REPLACE); an inlined import only fills a gap
(INSERT OR IGNORE), so precedence holds regardless of processing order.

**Obsolete terms are kept and flagged, not dropped.** An obsolete ENVO term
still tells you what a mention meant. It must not be a link target, but
"matched only an obsolete term" is a distinguishable, informative outcome, and
that cannot be reported if the row was never loaded.

Normaliser coupling
-------------------
``alias.norm`` is produced by ``mention_norm.normalize_key``, the same function
the matcher later runs over mentions. If the two diverge, exact match silently
under-fires — no error, just a lower link rate that reads as a property of the
data. ``NORMALIZER_VERSION`` is written into ``build_meta`` so the matcher can
refuse a stale artifact loudly instead.

Usage
-----
    python -m src.linking.authorities.compile_db                  # ontologies
    python -m src.linking.authorities.compile_db --group gbif
    python -m src.linking.authorities.compile_db --group geonames
    python -m src.linking.authorities.compile_db --group wdpa
    python -m src.linking.authorities.compile_db --group gmba
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import logging
import re
import sqlite3
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from src.linking.authorities.registry import (
    AUTHORITIES, GROUPS, UNIVERSAL_TYPE, Authority, artifact_path, file_sha256,
    load_manifest,
)
from src.linking.mention_norm import NORMALIZER_VERSION, normalize_display, normalize_key

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2"
BATCH = 100_000

_OBO_PREFIX = "http://purl.obolibrary.org/obo/"

_SCOPE = {
    "hasExactSynonym": "exact",
    "hasNarrowSynonym": "narrow",
    "hasBroadSynonym": "broad",
    "hasRelatedSynonym": "related",
}

CONFIDENT_SCOPES = ("label", "exact", "vernacular")

# ── Upstream scope errors ────────────────────────────────────────
#
# Corrections to synonym scopes that are wrong in the released ontology, keyed
# by (concept URI, normalised alias). Data repair, deliberately not a matching
# heuristic: each entry names two rows in one release and changes nothing else.
# The matcher cannot do this job, because a mis-scoped synonym is
# string-identical to a correct one.
#
# ENVO ships `mountain` and `seamount` with their scopes swapped for this pair:
#
#     ENVO:00000081  mountain   hasRelatedSynonym  "mountains"
#     ENVO:00000264  seamount   hasExactSynonym    "mountains"
#
# `related` is not an identity scope, so the correct concept is excluded and the
# undersea one wins every time: all 14 mentions of `mountains` in the corpus
# resolved to *seamount*, in a corpus about mountain biodiversity. Singular
# `mountain` was unaffected, which is what makes it a data bug rather than a
# policy one.
#
# Keep this table tiny and report upstream. Corrections that no longer fire are
# listed in `build_meta` so an ontology upgrade shows which entries went stale.
OBO_SCOPE_CORRECTIONS = {
    (f"{_OBO_PREFIX}ENVO_00000264", "mountains"): "related",
    (f"{_OBO_PREFIX}ENVO_00000081", "mountains"): "exact",
}

# ── Blocked aliases (later-tier vocabularies only) ──────────────
#
# Names a later-tier vocabulary lists but that must not be matched, reviewed on
# the DeepSeek second_iteration run (2026-11-16). Left out at compile time, so
# the concept stays and only the name stops reaching it. Two kinds:
#
#   * wrong mappings — a synonym that means something else in our papers;
#   * generic words — entries the thesauri carry ("results", "total") that name
#     nothing in particular in running text, so a link is noise, not grounding.
#
# Keyed by source; "*" applies to every later-tier source. The core ontologies
# (ENVO, PATO, GO, ECOCORE) are not affected: their scope errors go in
# OBO_SCOPE_CORRECTIONS. Singular and plural are listed separately because the
# matcher tries both.
_GENERIC_WORDS = {
    "result", "results", "effect", "effects", "factor", "factors", "information",
    "group", "groups", "feature", "features", "inclusion", "strategy",
    "strategies", "total", "maximum", "minimum", "level", "levels", "direct",
    "specific", "primary", "effective", "elevated", "saturated", "limitation",
    "limitations", "constraint", "constraints", "annual", "availability", "base", "net", "collection",
    "collections", "space", "pattern", "patterns",
}
ALIAS_BLOCKLIST: Dict[str, frozenset] = {
    "*": frozenset(_GENERIC_WORDS),
    "envthes": frozenset({
        "medium",                       # altLabel of "matrix"
        "sample", "samples",            # altLabel of "sampling theory"
        "minute",                       # the unit "min"; text uses "minute" = tiny
        "species accumulation curve",   # a different curve from species-area
    }),
    "agrovoc": frozenset({"twig", "twigs"}),          # altLabel of "spurs"
    "pco": frozenset({"taxonomic group"}),            # exact synonym of "species"
}
LATER_TIER_GROUPS = frozenset({"extensions", "envthes", "agrovoc", "mesh"})


def _blocked(group: str, source: str, norm: str) -> bool:
    if group not in LATER_TIER_GROUPS:
        return False
    return norm in ALIAS_BLOCKLIST["*"] or norm in ALIAS_BLOCKLIST.get(source, ())


# ── GBIF filters ─────────────────────────────────────────────────
#
# Measured over the 7,746,724-row backbone:
#   species 4,994,322 | unranked 1,275,874 | genus 547,518 | variety 421,934
#   subspecies 380,481 | form 87,936 | family 34,356 | order 3,092 | ...
#
# ``unranked`` is dropped because it is not names: it is 1.3M UNITE fungal
# sequence identifiers ("SH1076374.09FU"). ``doubtful`` (300,247) is dropped
# because GBIF itself does not vouch for it. variety and form are dropped as
# below the resolution any ecology abstract writes at.
GBIF_RANKS = {"kingdom", "phylum", "class", "order", "family", "genus",
              "species", "subspecies"}
GBIF_SYNONYM_STATUS = {"synonym", "homotypic synonym", "heterotypic synonym",
                       "proparte synonym"}
GBIF_VERNACULAR_LANGS = {"en"}

# ── GeoNames filters ─────────────────────────────────────────────
#
# Not only a size cut — a precision one. GeoNames' long tail is 504k hills,
# 179k localities and 225k fourth-order admin units, an unusually rich source of
# collisions with ordinary English words. For a corpus of 154 sentences that is
# a false-positive generator, so the kept set is the feature codes that ecology
# writing actually names: ranges, plateaus, parks, reserves, regions, countries.
GEONAMES_KEEP = {
    "A": {"PCLI", "PCL", "PCLD", "PCLF", "PCLIX", "PCLS", "ADM1", "ADM2", "TERR", "ZN"},
    "T": {"MTS", "MT", "PK", "PKS", "PLAT", "PLATS", "RDGE", "VAL", "VALS", "PASS",
          "UPLD", "HLLS", "ISL", "ISLS", "CAPE", "CNYN", "DSRT", "PEN", "MASS",
          "RANGE", "SLP", "GRGE"},
    "L": {"PRK", "RESV", "RESN", "RESW", "RESF", "RESH", "AREA", "RGN", "CONT", "RESA"},
    "V": {"FRST", "FRSTS", "GRSLD", "SCRB", "HTH", "MDW", "TUND", "GROVE"},
}
GEONAMES_URI = "https://sws.geonames.org/{}/"
GBIF_URI = "https://www.gbif.org/species/{}"

SCHEMA = """
PRAGMA journal_mode = OFF;
PRAGMA synchronous  = OFF;

CREATE TABLE concept (
    uri        TEXT PRIMARY KEY,
    curie      TEXT,
    source     TEXT NOT NULL,
    label      TEXT NOT NULL,
    definition TEXT,
    namespace  TEXT,
    obsolete   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE alias (
    uri    TEXT NOT NULL,
    name   TEXT NOT NULL,
    norm   TEXT NOT NULL,
    scope  TEXT NOT NULL,
    source TEXT NOT NULL
);

-- The type gate, carried in the artifact so the matcher can route without
-- importing the Python registry.
CREATE TABLE source_serves (source TEXT NOT NULL, entity_type TEXT NOT NULL);

CREATE TABLE build_meta (key TEXT PRIMARY KEY, value TEXT);
"""

INDEXES = """
CREATE INDEX alias_norm_idx  ON alias(norm);
CREATE INDEX alias_uri_idx   ON alias(uri);
CREATE INDEX concept_src_idx ON concept(source);
CREATE INDEX serves_type_idx ON source_serves(entity_type);
CREATE VIRTUAL TABLE alias_fts USING fts5(name, uri UNINDEXED, tokenize='unicode61');
"""

# A parser yields ("concept", row) and ("alias", row) tuples, streamed rather
# than accumulated: GBIF alone would put ~4M concepts in memory at once.
Rec = Tuple[str, tuple]


# ── OBO Graphs ───────────────────────────────────────────────────

def _split_uri(uri: str) -> Tuple[Optional[str], Optional[str]]:
    """(source prefix, CURIE) for an OBO PURL, else (None, None).

    Non-OBO ids appear in these files (``go#goslim_agr`` and similar internal
    annotation properties). They are not concepts, so they are skipped rather
    than coerced into something that looks like one.
    """
    if not uri.startswith(_OBO_PREFIX):
        return None, None
    tail = uri[len(_OBO_PREFIX):]
    if "_" not in tail or "#" in tail or "/" in tail:
        return None, None
    prefix, local = tail.split("_", 1)
    if not prefix.isalnum():
        return None, None
    return prefix.lower(), f"{prefix}:{local}"


_CORRECTION_STAT = "scope_correction"


def _correction_stat(uri: str, norm: str, was: str, now: str) -> str:
    return f"{_CORRECTION_STAT}:{uri.rsplit('/', 1)[-1]}|{norm}|{was}->{now}"


def stale_corrections(all_stats: dict) -> List[str]:
    """Entries of ``OBO_SCOPE_CORRECTIONS`` that no correction fired for.

    A correction that stops firing means the release fixed it upstream, or the
    concept was retired — either way the entry is now dead weight pretending to
    be doing something. Surfaced at build time rather than discovered later.
    """
    fired = {k.split(":", 1)[1].rsplit("|", 1)[0]
             for s in all_stats.values() for k in s
             if k.startswith(f"{_CORRECTION_STAT}:")}
    return sorted(f"{uri.rsplit('/', 1)[-1]}|{norm}"
                  for uri, norm in OBO_SCOPE_CORRECTIONS
                  if f"{uri.rsplit('/', 1)[-1]}|{norm}" not in fired)


def parse_obograph(auth: Authority, stats: Counter) -> Iterator[Rec]:
    with auth.path.open("r", encoding="utf-8") as fh:
        doc = json.load(fh)
    nodes = (n for g in doc.get("graphs") or [] for n in g.get("nodes") or [])
    yield from _obograph_records(auth, nodes, stats)


def _obograph_records(auth: Authority, nodes, stats: Counter) -> Iterator[Rec]:
    """Concept and alias rows from OBO Graph nodes (JSON, or built from OWL by
    ``parse_obo_owl`` in the same shape)."""
    native = auth.key.split("_", 1)[0]
    if True:
        for node in nodes:
            stats["rows"] += 1
            if node.get("type") != "CLASS":
                continue
            uri = node.get("id") or ""
            source, curie = _split_uri(uri)
            if not source:
                continue
            label = normalize_display(node.get("lbl"))
            if not label:
                continue

            meta = node.get("meta") or {}
            ns = None
            for bpv in (meta.get("basicPropertyValues") or []):
                if str(bpv.get("pred", "")).endswith("hasOBONamespace"):
                    ns = bpv.get("val")
                    break
            # GO ships three ontologies in one file. Filter only the file's own
            # terms: an imported CHEBI term carries no GO namespace and would be
            # discarded by a blanket test.
            if auth.namespace_filter and source == native and ns != auth.namespace_filter:
                stats["skipped_namespace"] += 1
                continue

            obsolete = bool(meta.get("deprecated"))
            stats["concepts"] += 1
            stats["obsolete"] += int(obsolete)
            yield ("concept", (uri, curie, source, label,
                               (meta.get("definition") or {}).get("val") or None,
                               ns, int(obsolete), int(source == native)))
            yield ("alias", (uri, label, normalize_key(label), "label", source))
            for syn in (meta.get("synonyms") or []):
                scope = _SCOPE.get(str(syn.get("pred", "")).split("#")[-1])
                val = normalize_display(syn.get("val"))
                if scope and val:
                    norm = normalize_key(val)
                    corrected = OBO_SCOPE_CORRECTIONS.get((uri, norm))
                    if corrected and corrected != scope:
                        # Counted in stats like everything else, so build_meta
                        # can name the corrections that actually fired.
                        stats[_correction_stat(uri, norm, scope, corrected)] += 1
                        scope = corrected
                    stats[f"syn_{scope}"] += 1
                    yield ("alias", (uri, val, norm, scope, source))


# ── GBIF Darwin Core Archive ─────────────────────────────────────

def parse_gbif(auth: Authority, stats: Counter) -> Iterator[Rec]:
    """Taxon.tsv then VernacularName.tsv, streamed straight out of the zip.

    The taxonomic-synonym handling is the point of this parser, not a detail.
    GBIF marks 3.3M names as synonyms of an accepted taxon; each becomes an
    ALIAS on the accepted concept rather than a concept of its own. That single
    rule is what makes an old genus placement and its current name resolve to
    one node without any similarity threshold — the same mechanism that puts
    "Bornean Colugo" and "Galeopterus variegatus" on one URI.

    Synonyms pointing at an accepted taxon we filtered out become orphan
    aliases; they are removed in one SQL pass at the end rather than by holding
    4M accepted ids in memory to check against.
    """
    z = zipfile.ZipFile(auth.path)

    with z.open("Taxon.tsv") as fh:
        t = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
        hdr = t.readline().rstrip("\n").split("\t")
        ix = {c: i for i, c in enumerate(hdr)}
        i_id, i_acc = ix["taxonID"], ix["acceptedNameUsageID"]
        i_sci, i_can = ix["scientificName"], ix["canonicalName"]
        i_rank, i_status = ix["taxonRank"], ix["taxonomicStatus"]

        for line in t:
            p = line.rstrip("\n").split("\t")
            if len(p) <= i_status:
                continue
            stats["rows"] += 1
            if p[i_rank] not in GBIF_RANKS:
                stats["skipped_rank"] += 1
                continue
            status = p[i_status]
            canonical = normalize_display(p[i_can]) or normalize_display(p[i_sci])
            if not canonical:
                continue

            if status == "accepted":
                uri = GBIF_URI.format(p[i_id])
                stats["concepts"] += 1
                yield ("concept", (uri, f"gbif:{p[i_id]}", "gbif", canonical,
                                   None, p[i_rank], 0, 1))
                yield ("alias", (uri, canonical, normalize_key(canonical),
                                 "label", "gbif"))
                sci = normalize_display(p[i_sci])
                if sci and sci != canonical:
                    # scientificName carries the authorship string; it is the
                    # same name, so it is an exact alias.
                    yield ("alias", (uri, sci, normalize_key(sci), "exact", "gbif"))
            elif status in GBIF_SYNONYM_STATUS and p[i_acc]:
                stats["synonyms"] += 1
                yield ("alias", (GBIF_URI.format(p[i_acc]), canonical,
                                 normalize_key(canonical), "exact", "gbif"))
            else:
                stats["skipped_status"] += 1

    with z.open("VernacularName.tsv") as fh:
        t = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
        hdr = t.readline().rstrip("\n").split("\t")
        ix = {c: i for i, c in enumerate(hdr)}
        i_id, i_name, i_lang = ix["taxonID"], ix["vernacularName"], ix["language"]
        for line in t:
            p = line.rstrip("\n").split("\t")
            if len(p) <= i_lang or p[i_lang] not in GBIF_VERNACULAR_LANGS:
                continue
            name = normalize_display(p[i_name])
            if not name:
                continue
            stats["vernacular"] += 1
            yield ("alias", (GBIF_URI.format(p[i_id]), name,
                             normalize_key(name), "vernacular", "gbif"))


# ── GeoNames dump ────────────────────────────────────────────────

def parse_geonames(auth: Authority, stats: Counter) -> Iterator[Rec]:
    """allCountries.txt: 19 tab-separated columns, no header.

    ``alternatenames`` (column 3) is a comma-separated list of name variants for
    the same place, so those are exact aliases rather than related ones — they
    denote the identical feature, just in another language or transliteration.
    The column does also carry the occasional URL and bare numeric code, which
    are skipped.
    """
    z = zipfile.ZipFile(auth.path)
    with z.open("allCountries.txt") as fh:
        for line in io.TextIOWrapper(fh, encoding="utf-8", errors="replace"):
            p = line.rstrip("\n").split("\t")
            if len(p) < 19:
                continue
            stats["rows"] += 1
            if p[7] not in GEONAMES_KEEP.get(p[6], ()):
                continue
            name = normalize_display(p[1])
            if not name:
                continue
            uri = GEONAMES_URI.format(p[0])
            stats["concepts"] += 1
            yield ("concept", (uri, f"geonames:{p[0]}", "geonames", name,
                               None, f"{p[6]}.{p[7]}", 0, 1))
            yield ("alias", (uri, name, normalize_key(name), "label", "geonames"))

            seen = {normalize_key(name)}
            for raw in [p[2]] + p[3].split(","):
                alt = normalize_display(raw)
                if not alt or "://" in alt or alt.isdigit():
                    continue
                key = normalize_key(alt)
                if key and key not in seen:
                    seen.add(key)
                    stats["alt_names"] += 1
                    yield ("alias", (uri, alt, key, "exact", "geonames"))


WDPA_URI = "https://www.protectedplanet.net/{}"
# Statuses of an area that exists; "Proposed" ones may never be designated.
WDPA_STATUSES = {"Designated", "Established", "Inscribed", "Adopted"}


def wdpa_full_name(name: str, designation: str) -> Optional[str]:
    """The name a paper would use: "Monduli" + "Forest Reserve" ->
    "Monduli Forest Reserve"; a name already carrying its designation
    ("Kilimanjaro National Park") is kept. A name that IS only a designation
    ("National Park") names nothing in particular, so it gives None."""
    name, designation = normalize_display(name), normalize_display(designation)
    if not name:
        return None
    n, d = normalize_key(name), normalize_key(designation)
    if n == d:
        return None
    return name if not d or d in n else f"{name} {designation}"


def parse_wdpa(auth: Authority, stats: Counter) -> Iterator[Rec]:
    """WDPA public CSV: one row per protected area (SITE_ID).

    Indexed under full names only, from NAME (the official, often local-language
    name) and NAME_ENG ("Vuon quoc gia Phuoc Binh" / "Phuoc Binh"); each also
    without hyphens, since papers write "Bidoup Nui Ba" for "Bidoup-Nui Ba".
    ``namespace`` holds "<designation type>|<designation>|<ISO3>", which the
    matcher reads to prefer a national designation over the World Heritage or
    biosphere record of the same area.
    """
    z = zipfile.ZipFile(auth.path)
    member = next(n for n in z.namelist()
                  if n.startswith("WDPA_") and n.endswith("_Public_csv.csv"))
    with z.open(member) as fh:
        for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig")):
            stats["rows"] += 1
            if row.get("STATUS") not in WDPA_STATUSES:
                stats["skipped_status"] += 1
                continue
            desig = row.get("DESIG_ENG") or ""
            names = [wdpa_full_name(row.get(c) or "", desig) for c in ("NAME", "NAME_ENG")]
            names = [n for n in names if n]
            if not names:
                stats["skipped_no_name"] += 1
                continue
            uri = WDPA_URI.format(row["SITE_ID"])
            label = names[-1] if row.get("NAME_ENG") else names[0]
            stats["concepts"] += 1
            yield ("concept", (uri, f"wdpa:{row['SITE_ID']}", "wdpa", label, None,
                               f"{row.get('DESIG_TYPE') or ''}|{desig}|{row.get('ISO3') or ''}",
                               0, 1))
            seen = set()
            for i, nm in enumerate(names):
                for variant in (nm, nm.replace("-", " ")):
                    key = normalize_key(variant)
                    if key and key not in seen:
                        seen.add(key)
                        yield ("alias", (uri, variant, key,
                                         "label" if variant == label else "exact", "wdpa"))


GMBA_URI = "urn:gmba:v2:{}"
# Features a mention can be linked to. The others stay concepts, so a range's
# parents can be named, but get no alias: "Africa" in GMBA is the mountains of
# Africa, "Madagascar" the island's mountain system.
GMBA_LINKABLE = {"Mountain range with well-recognized name",
                 "Geographically-defined sub-range", "Highland or plateau",
                 "Area dominated by a single large peak", "Point Defined Range",
                 "Escarpment / Canyon"}
_GMBA_QUALIFIER = re.compile(r"\s*\([^)]*\)\s*$")


def read_dbf(data: bytes) -> Iterator[dict]:
    """Rows of a dBase III table, as {field: stripped text}. Stdlib only."""
    import struct
    n, hlen, rlen = struct.unpack("<IHH", data[4:12])
    fields, off = [], 32
    while data[off] != 0x0D:
        b = data[off:off + 32]
        length = b[16] + (b[17] << 8 if chr(b[11]) == "C" else 0)
        fields.append((b[:11].split(b"\0")[0].decode("ascii"), length))
        off += 32
    for i in range(n):
        rec = data[hlen + i * rlen: hlen + (i + 1) * rlen]
        if rec[:1] == b"*":                 # deleted record
            continue
        pos, row = 1, {}
        for name, length in fields:
            row[name] = rec[pos:pos + length].decode("utf-8", "replace").strip()
            pos += length
        yield row


def gmba_parent(path_id: str) -> Optional[str]:
    """"12154 > 14066 > 12149 > 12025" -> "12149"."""
    ids = [p.strip() for p in (path_id or "").split(">") if p.strip()]
    return ids[-2] if len(ids) > 1 else None


def parse_gmba(auth: Authority, stats: Counter) -> Iterator[Rec]:
    """GMBA Inventory v2 attribute table (the .dbf inside the shapefile zip).

    ``namespace`` holds "<feature>|<parent GMBA id>", which is how the graph
    walks up the hierarchy; ``definition`` holds the Wikidata URL when there is
    one. Names: DBaseName, MapName, Name_EN and AsciiName, each also without a
    trailing qualifier ("Sierra Nevada (USA)" -> "Sierra Nevada", so the three
    Sierra Nevadas tie instead of none matching).
    """
    z = zipfile.ZipFile(auth.path)
    member = next(n for n in z.namelist()
                  if n.endswith(".dbf") and not n.startswith("__MACOSX"))
    for row in read_dbf(z.read(member)):
        stats["rows"] += 1
        gid = row["GMBA_V2_ID"]
        label = normalize_display(row.get("Name_EN") or row.get("DBaseName") or "")
        if not gid or not label:
            continue
        uri = GMBA_URI.format(gid)
        stats["concepts"] += 1
        yield ("concept", (uri, f"gmba:{gid}", "gmba", label,
                           row.get("WikiDataUR") or None,
                           f"{row.get('Feature', '')}|{gmba_parent(row.get('Path_ID')) or ''}",
                           0, 1))
        if row.get("Feature") not in GMBA_LINKABLE:
            stats["not_linkable"] += 1
            continue
        seen = set()
        for col in ("Name_EN", "DBaseName", "MapName", "AsciiName"):
            raw = normalize_display(row.get(col) or "")
            if not raw or raw.endswith("(nn)"):
                continue
            for name in (raw, _GMBA_QUALIFIER.sub("", raw)):
                key = normalize_key(name)
                if key and key not in seen:
                    seen.add(key)
                    stats["aliases"] += 1
                    yield ("alias", (uri, name, key,
                                     "label" if name == label else "exact", "gmba"))




# ── OBO ontologies published only as OWL (RDF/XML) ───────────────

_RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
_OWL = "{http://www.w3.org/2002/07/owl#}"
_RDFS = "{http://www.w3.org/2000/01/rdf-schema#}"
_OBOINOWL = "{http://www.geneontology.org/formats/oboInOwl#}"
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
_IAO_DEFINITION = "{http://purl.obolibrary.org/obo/}IAO_0000115"
# The Plant Ontology writes language and scope into the synonym string:
# "corteza (Spanish, exact)", "portion of bark tissue (exact)".
_INLINE_SCOPE = re.compile(
    r"^(?P<text>.*?)\s*\((?:(?P<lang>[A-Za-z][A-Za-z ]*),\s*)?"
    r"(?:exact|narrow|broad|related)\)$")


def _english(el) -> bool:
    lang = el.get(_XML_LANG)
    return not lang or lang.lower().startswith("en")


def _owl_class_node(el) -> Optional[dict]:
    """One top-level owl:Class as an OBO Graph node dict."""
    uri = el.get(f"{_RDF}about")
    if not uri:
        return None
    label = next((c.text for c in el.findall(f"{_RDFS}label")
                  if c.text and _english(c)), None)
    meta: dict = {"synonyms": []}
    definition = next((c.text for c in el.findall(_IAO_DEFINITION) if c.text), None)
    if definition:
        meta["definition"] = {"val": definition}
    deprecated = el.find(f"{_OWL}deprecated")
    if deprecated is not None and (deprecated.text or "").strip().lower() == "true":
        meta["deprecated"] = True
    ns = el.find(f"{_OBOINOWL}hasOBONamespace")
    if ns is not None and ns.text:
        meta["basicPropertyValues"] = [{"pred": "hasOBONamespace", "val": ns.text}]
    for pred in _SCOPE:
        for c in el.findall(f"{_OBOINOWL}{pred}"):
            if not c.text or not _english(c):
                continue
            text = c.text
            m = _INLINE_SCOPE.match(text)
            if m:
                if m.group("lang") and m.group("lang").strip().lower() != "english":
                    continue
                text = m.group("text")
            meta["synonyms"].append({"pred": pred, "val": text})
    return {"id": uri, "type": "CLASS", "lbl": label, "meta": meta}


def parse_obo_owl(auth: Authority, stats: Counter) -> Iterator[Rec]:
    """An OBO ontology released only as RDF/XML OWL (PCO, PO, FLOPO, PPO).

    Turned into OBO Graph nodes and handed to the same code as the JSON
    releases, so synonym scopes, imports and obsoletes are treated identically.
    Only top-level classes are read; the anonymous ones inside restrictions are
    not concepts.
    """
    def nodes():
        depth = 0
        for event, el in ET.iterparse(str(auth.path), events=("start", "end")):
            if event == "start":
                depth += 1
                continue
            depth -= 1
            if depth == 1:                 # a direct child of rdf:RDF
                if el.tag == f"{_OWL}Class":
                    node = _owl_class_node(el)
                    if node:
                        yield node
                el.clear()
    yield from _obograph_records(auth, nodes(), stats)


# ── EnvThes (CSV export of the SKOS thesaurus) ───────────────────

# Thesaurus labels shorter than this are not matched: element symbols and
# variables ("B", "Ca", "K", "d") that only collide with stray letters in text.
THESAURUS_MIN_LABEL = 3
ENVTHES_MIN_ALT = THESAURUS_MIN_LABEL


def parse_envthes_csv(auth: Authority, stats: Counter) -> Iterator[Rec]:
    """EnvThes.csv: metadata rows, PREFIX rows, then one row per concept under
    a header starting "Identifier". Replaced concepts (dct:isReplacedBy) are
    obsolete — EnvThes keeps the old duplicate rows ("ferns" twice)."""
    with auth.path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    prefixes = {r[1]: r[2] for r in rows if r and r[0] == "PREFIX" and len(r) > 2}
    start = next(i for i, r in enumerate(rows) if r and r[0] == "Identifier")
    head = rows[start]
    col = {name.split("(")[0]: i for i, name in enumerate(head)}

    def expand(curie: str) -> str:
        p, _, local = curie.partition(":")
        return prefixes[p] + local if p in prefixes and local else curie

    for r in rows[start + 1:]:
        if not r or not r[0].strip():
            continue
        stats["rows"] += 1
        get = lambda name: (r[col[name]] if name in col and col[name] < len(r) else "").strip()
        uri = expand(r[0].strip())
        label = normalize_display(get("skos:prefLabel@en"))
        if not label:
            continue
        obsolete = bool(get("dct:isReplacedBy"))
        local = uri.rstrip("/").rsplit("/", 1)[-1]
        stats["concepts"] += 1
        stats["obsolete"] += int(obsolete)
        yield ("concept", (uri, f"EnvThes:{local}", "envthes", label,
                           get("skos:definition@en") or None, None, int(obsolete), 1))
        if len(normalize_key(label)) >= THESAURUS_MIN_LABEL:
            yield ("alias", (uri, label, normalize_key(label), "label", "envthes"))
        else:
            stats["skipped_short_label"] += 1
        for alt in get("skos:altLabel@en").split(","):
            alt = normalize_display(alt)
            if len(alt) >= ENVTHES_MIN_ALT:
                stats["syn_exact"] += 1
                yield ("alias", (uri, alt, normalize_key(alt), "exact", "envthes"))
            elif alt:
                stats["skipped_short_alt"] += 1


# ── AGROVOC (SKOS-XL N-Triples) ──────────────────────────────────

_NT = re.compile(r'^<([^>]+)> <([^>]+)> (.+) \.$')
_SKOS = "http://www.w3.org/2004/02/skos/core#"
_SKOSXL = "http://www.w3.org/2008/05/skos-xl#"
_AGRONTOLOGY = "http://aims.fao.org/aos/agrontology#"
_EN_LITERAL = re.compile(r'^"((?:[^"\\]|\\.)*)"@en$')


def _nt_unescape(s: str) -> str:
    return json.loads(f'"{s}"') if "\\" in s else s


def parse_skos_nt_zip(auth: Authority, stats: Counter) -> Iterator[Rec]:
    """AGROVOC core: concepts point at skosxl:Label nodes, which carry the text.

    One pass collects concept types, the concept->label links, English label
    literals and replacements; concepts are emitted at the end. Only English
    labels; prefLabel is the label, altLabel an exact synonym, hiddenLabel
    (search variants and misspellings) is not used.
    """
    concepts: set = set()
    replaced: set = set()
    excluded: set = set()             # taxa and places: GBIF's and GeoNames' job
    links: List[Tuple[str, str, str]] = []           # (concept, label node, scope)
    literal: Dict[str, str] = {}
    want = {f"{_SKOSXL}prefLabel": "label", f"{_SKOSXL}altLabel": "exact"}
    z = zipfile.ZipFile(auth.path)
    member = next(n for n in z.namelist() if n.endswith(".nt"))
    with z.open(member) as raw:
        for line in io.TextIOWrapper(raw, encoding="utf-8"):
            m = _NT.match(line.rstrip("\n"))
            if not m:
                continue
            subj, pred, obj = m.groups()
            if pred == f"{_SKOSXL}literalForm":
                lm = _EN_LITERAL.match(obj)
                if lm:
                    literal[subj] = _nt_unescape(lm.group(1))
            elif pred in want:
                links.append((subj, obj.strip("<>"), want[pred]))
            elif pred.endswith("22-rdf-syntax-ns#type") and obj == f"<{_SKOS}Concept>":
                concepts.add(subj)
            elif pred == "http://purl.org/dc/terms/isReplacedBy":
                replaced.add(subj)
            elif pred == f"{_AGRONTOLOGY}hasTaxonomicRank":
                excluded.add(subj)
            elif (pred == f"{_AGRONTOLOGY}isPartOfSubvocabulary"
                  and obj.startswith('"Geographical')):
                excluded.add(subj)
    stats["rows"] = len(concepts)
    labels: Dict[str, str] = {}
    aliases: Dict[str, List[Tuple[str, str]]] = {}
    for c, node, scope in links:
        text = literal.get(node)
        if c not in concepts or not text:
            continue
        if scope == "label":
            labels[c] = normalize_display(text)
        aliases.setdefault(c, []).append((normalize_display(text), scope))
    stats["skipped_taxon_or_place"] = len(excluded & set(labels))
    for c in sorted(labels):
        if c in excluded:
            continue
        obsolete = c in replaced
        stats["concepts"] += 1
        stats["obsolete"] += int(obsolete)
        yield ("concept", (c, f"AGROVOC:{c.rsplit('/', 1)[-1]}", "agrovoc",
                           labels[c], None, None, int(obsolete), 1))
        for text, scope in aliases[c]:
            if len(normalize_key(text)) < THESAURUS_MIN_LABEL:
                stats["skipped_short_label"] += 1
                continue
            stats[f"syn_{scope}"] += 1
            yield ("alias", (c, text, normalize_key(text), scope, "agrovoc"))
    stats["skipped_no_english_label"] = len(concepts) - len(labels)


# ── MeSH descriptors ─────────────────────────────────────────────

MESH_URI = "http://id.nlm.nih.gov/mesh/{}"
# Tree-number prefixes whose descriptors are not linked (a descriptor is kept
# when ANY of its tree numbers falls outside them):
#   B   Organisms                   GBIF grounds taxa
#   Z   Geographicals               GeoNames / GMBA / WDPA ground places
#   V   Publication Characteristics `map` -> Map, `collection` -> Collection
#   M   Named Groups                `minor` -> Minors, `east african` -> East African People
#   F   Psychiatry and Psychology   `role` -> Role
#   L   Information Science         `feedbacks` -> Feedback
#   H02 Health Occupations          `specialization` -> the medical specialty (11x)
# The last five were measured on second_iteration (2026-11-16): 21 of the 113
# MeSH links, all wrong, and no correct one lost. H01 (natural sciences: Ecology)
# stays.
MESH_EXCLUDED_BRANCHES = ("B", "Z", "V", "M", "F", "L", "H02")
_MESH_RELATION_SCOPE = {"NRW": "narrow", "BRD": "broad", "REL": "related"}


def _mesh_singular(term: str) -> Optional[str]:
    """`Forests` -> `Forest`, so a singular mention finds a plural heading.

    MeSH names countable things in the plural and the matcher only singularises
    the MENTION (resolve_corpus._try_singular), so without this `forest` never
    reaches `Forests`. Imported lazily: cluster pulls in WordNet, which the
    other parsers do not need.
    """
    from src.linking.cluster import singular_form
    return singular_form(term)


def parse_mesh(auth: Authority, stats: Counter) -> Iterator[Rec]:
    """NLM's descriptor XML (descYYYY.gz), streamed record by record.

    Kept: descriptors with at least one tree number outside
    MESH_EXCLUDED_BRANCHES. Dropped
    descriptors still have their record read, nothing more.

    Scopes, from NLM's own concept structure rather than guessed: every term of
    the PREFERRED concept is an exact synonym (the descriptor name is the label);
    a non-preferred concept's terms take its ConceptRelation to the preferred one
    (NRW -> narrow, BRD -> broad, REL -> related), which the matcher never uses
    for identity. `namespace` holds the tree numbers, `definition` the preferred
    concept's scope note.
    """
    with auth.path.open("rb") as raw:
        gz = raw.read(2) == b"\x1f\x8b"
    # Either form: NLM's server decompresses in transit, a manual download not.
    with (gzip.open(auth.path, "rb") if gz else auth.path.open("rb")) as fh:
        for _, el in ET.iterparse(fh, events=("end",)):
            if el.tag != "DescriptorRecord":
                continue
            stats["rows"] += 1
            ui = el.findtext("DescriptorUI")
            label = normalize_display(el.findtext("DescriptorName/String") or "")
            trees = [t.text for t in el.findall("TreeNumberList/TreeNumber") if t.text]
            if not ui or not label:
                el.clear()
                continue
            if not trees:
                stats["skipped_no_tree"] += 1
                el.clear()
                continue
            if all(t.startswith(MESH_EXCLUDED_BRANCHES) for t in trees):
                stats["skipped_branch"] += 1
                el.clear()
                continue

            uri = MESH_URI.format(ui)
            definition = None
            terms: List[Tuple[str, str]] = []          # (term, scope)
            for concept in el.findall("ConceptList/Concept"):
                preferred = concept.get("PreferredConceptYN") == "Y"
                if preferred:
                    note = concept.findtext("ScopeNote")
                    definition = " ".join(note.split()) if note else None
                    scope = "exact"
                else:
                    scope = "related"
                    cui = concept.findtext("ConceptUI")
                    for rel in concept.findall("ConceptRelationList/ConceptRelation"):
                        if rel.findtext("Concept2UI") == cui:
                            scope = _MESH_RELATION_SCOPE.get(rel.get("RelationName"), "related")
                for term in concept.findall("TermList/Term/String"):
                    if term.text:
                        terms.append((normalize_display(term.text), scope))
            el.clear()

            stats["concepts"] += 1
            yield ("concept", (uri, f"MESH:{ui}", "mesh", label, definition,
                               ";".join(sorted(trees)), 0, 1))
            yield ("alias", (uri, label, normalize_key(label), "label", "mesh"))
            for term, scope in terms:
                key = normalize_key(term)
                if not key:
                    continue
                if not (scope == "exact" and key == normalize_key(label)):
                    stats[f"syn_{scope}"] += 1
                    yield ("alias", (uri, term, key, scope, "mesh"))
                if (scope == "exact" and "," not in term
                        and not any(ch.isdigit() for ch in term)
                        and not term.split()[-1].isupper()):
                    # Inverted entry terms ("Forests, Tropical") are not phrases a
                    # paper writes, so they get no singular; nor do acronyms
                    # ("TENS" is not the plural of "TEN" — that matched `ten`).
                    sing = _mesh_singular(term)
                    if sing and normalize_key(sing) != key:
                        stats["singular_added"] += 1
                        yield ("alias", (uri, sing, normalize_key(sing), "exact", "mesh"))


PARSERS = {"obograph": parse_obograph, "gbif_dwca": parse_gbif,
           "geonames_dump": parse_geonames, "wdpa_csv": parse_wdpa,
           "gmba_dbf": parse_gmba, "mesh_xml": parse_mesh,
           "obo_owl": parse_obo_owl, "envthes_csv": parse_envthes_csv,
           "skos_nt_zip": parse_skos_nt_zip}


# ── build ────────────────────────────────────────────────────────

def build(group: str, out: Optional[Path] = None) -> int:
    keys = GROUPS[group]
    out = out or artifact_path(group)

    missing = [k for k in keys if not AUTHORITIES[k].path.exists()]
    if missing:
        print(f"snapshots not fetched: {', '.join(missing)}\n"
              f"run: python -m src.linking.authorities.fetch "
              f"--key {' --key '.join(missing)}", file=sys.stderr)
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    all_stats = {}

    try:
        conn.executescript(SCHEMA)
        for key in keys:
            auth = AUTHORITIES[key]
            parser = PARSERS.get(auth.fmt)
            if parser is None:
                print(f"  {key:10s} no parser for format {auth.fmt!r}", file=sys.stderr)
                return 1
            stats: Counter = Counter()
            print(f"  parsing {key} ...", file=sys.stderr)

            cbuf: List[tuple] = []
            abuf: List[tuple] = []
            for kind, row in parser(auth, stats):
                if kind == "concept":
                    cbuf.append(row)
                    if len(cbuf) >= BATCH:
                        _flush_concepts(conn, cbuf)
                else:
                    if _blocked(group, row[4], row[2]):
                        stats["blocked_alias"] += 1
                        continue
                    abuf.append(row)
                    if len(abuf) >= BATCH:
                        conn.executemany(
                            "INSERT INTO alias(uri,name,norm,scope,source) VALUES (?,?,?,?,?)",
                            abuf)
                        abuf.clear()
            _flush_concepts(conn, cbuf)
            if abuf:
                conn.executemany(
                    "INSERT INTO alias(uri,name,norm,scope,source) VALUES (?,?,?,?,?)",
                    abuf)
            conn.commit()
            all_stats[key] = dict(stats)
            print(f"  {key:10s} {stats['concepts']:>9,} concepts from "
                  f"{stats['rows']:>10,} rows", file=sys.stderr)

        # A universal authority is written once against the "*" marker rather
        # than enumerated: the schema's off-schema labels (NEGATION, CHANGE…)
        # cannot be listed in advance, and they must route too.
        serves_rows = []
        for k in keys:
            src = AUTHORITIES[k].key.split("_", 1)[0]
            if AUTHORITIES[k].universal:
                serves_rows.append((src, UNIVERSAL_TYPE))
            serves_rows += [(src, et) for et in AUTHORITIES[k].serves]
        conn.executemany(
            "INSERT INTO source_serves(source,entity_type) VALUES (?,?)", serves_rows)

        # Aliases whose concept was filtered out (a GO molecular_function term,
        # a GBIF synonym of a dropped taxon) point at nothing.
        orphans = conn.execute(
            "DELETE FROM alias WHERE uri NOT IN (SELECT uri FROM concept)").rowcount
        conn.commit()

        # De-duplicate. The same alias legitimately arrives more than once — a
        # PATO term inlined into ENVO carries its synonyms in both files, and a
        # GBIF taxon can hold several vernacular rows that normalise alike.
        # Done as a rebuild rather than a UNIQUE constraint because the implicit
        # index would slow the multi-million-row bulk load it exists to protect.
        before = conn.execute("SELECT COUNT(*) FROM alias").fetchone()[0]
        conn.executescript("""
            CREATE TABLE alias_dedup AS
                SELECT uri, name, norm, scope, source FROM alias
                GROUP BY uri, norm, scope;
            DROP TABLE alias;
            ALTER TABLE alias_dedup RENAME TO alias;
        """)
        dupes = before - conn.execute("SELECT COUNT(*) FROM alias").fetchone()[0]
        conn.commit()

        print("  indexing ...", file=sys.stderr)
        conn.executescript(INDEXES)
        # Populate FTS after the bulk load: incremental index maintenance during
        # a multi-million-row insert is dramatically slower than one build.
        conn.execute("INSERT INTO alias_fts(name, uri) SELECT name, uri FROM alias")

        n_c = conn.execute("SELECT COUNT(*) FROM concept").fetchone()[0]
        n_a = conn.execute("SELECT COUNT(*) FROM alias").fetchone()[0]
        manifest = load_manifest()
        meta = {
            "group": group,
            "schema_version": SCHEMA_VERSION,
            "normalizer_version": NORMALIZER_VERSION,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "authorities": json.dumps(
                {k: {"pinned_version": AUTHORITIES[k].version,
                     "payload_version": (manifest.get(k) or {}).get("payload_version"),
                     "sha256": (manifest.get(k) or {}).get("sha256")}
                 for k in keys}, sort_keys=True),
            "parse_stats": json.dumps(all_stats, sort_keys=True),
            "scope_corrections": json.dumps(
                {"declared": sorted(f"{u.rsplit('/', 1)[-1]}|{n}"
                                    for u, n in OBO_SCOPE_CORRECTIONS),
                 "stale": stale_corrections(all_stats)}, sort_keys=True),
            "alias_blocklist": json.dumps(
                {k: sorted(v) for k, v in ALIAS_BLOCKLIST.items()}, sort_keys=True)
                if group in LATER_TIER_GROUPS else "[]",
            "n_concepts": str(n_c),
            "n_aliases": str(n_a),
            "orphan_aliases_dropped": str(orphans),
            "duplicate_aliases_dropped": str(dupes),
        }
        conn.executemany("INSERT INTO build_meta(key,value) VALUES (?,?)",
                         sorted(meta.items()))
        conn.commit()
    finally:
        conn.close()

    tmp.replace(out)
    print(f"\n  wrote {out}  ({out.stat().st_size/1e6:,.1f} MB)")
    fired = sum(v for s in all_stats.values() for k, v in s.items()
                if k.startswith(f"{_CORRECTION_STAT}:"))
    if fired:
        print(f"  {fired} upstream synonym scope(s) corrected")
    stale = stale_corrections(all_stats)
    if stale and any(AUTHORITIES[k].fmt == "obograph" for k in keys):
        print(f"  WARNING scope correction(s) never fired, so they are now dead "
              f"entries or the concept moved: {', '.join(stale)}", file=sys.stderr)
    print(f"  {n_c:,} concepts, {n_a:,} aliases"
          f"{f', {orphans:,} orphan' if orphans else ''}"
          f"{f', {dupes:,} duplicate' if dupes else ''}"
          f"{' aliases dropped' if (orphans or dupes) else ''}")
    print(f"  sha256 {file_sha256(out)}")
    return 0


def _flush_concepts(conn: sqlite3.Connection, buf: List[tuple]) -> None:
    """Native terms overwrite; inlined imports only fill gaps.

    Two statements rather than one because the precedence has to hold whichever
    order the files are read in — see the module docstring.
    """
    if not buf:
        return
    native = [r[:7] for r in buf if r[7]]
    imported = [r[:7] for r in buf if not r[7]]
    sql = ("INSERT OR {} INTO concept"
           "(uri,curie,source,label,definition,namespace,obsolete)"
           " VALUES (?,?,?,?,?,?,?)")
    if native:
        conn.executemany(sql.format("REPLACE"), native)
    if imported:
        conn.executemany(sql.format("IGNORE"), imported)
    buf.clear()


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default="ontologies", choices=sorted(GROUPS),
                    help="which artifact to build (default: ontologies)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return build(args.group, out=args.out)


if __name__ == "__main__":
    raise SystemExit(main())
