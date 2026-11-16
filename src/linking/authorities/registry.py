"""
Which external authorities we ground mentions against, and exactly which
snapshot of each one a given run used.

Why a registry rather than URLs scattered through the fetch code
----------------------------------------------------------------
Every number this pipeline produces is conditional on the vocabulary it matched
against. ENVO ships a release roughly monthly and GBIF rebuilds its backbone
several times a year, so "we linked 62% of ABIOTIC_ENTITY mentions" is not a
fact about the pipeline unless the vocabulary is named. A run that cannot say
which ENVO it used is not reproducible, and re-deriving that after the fact is
the wound `paper/TODO.md` documents for the annotation runs (4 of 16 carry
`run_meta`).

So: authorities are declared here with an explicit pinned version, fetched once,
hashed, and recorded in a manifest. The manifest — not the URL, and not the file
mtime — is what gets stamped into `run_meta`.

Why versions are pinned in this file rather than tracking "current"
-------------------------------------------------------------------
The OBO PURLs (`purl.obolibrary.org/obo/envo.obo`) redirect to the project's
**master branch**, not to a release. That is a moving target which can be
mid-edit: the ENVO master OBO on the day this was written fails to parse at all,
on an escaped comma inside an xref URL. Pinning to a release tag makes the fetch
reproducible and makes an upgrade a deliberate, reviewable edit to this file.

Why OBO Graphs JSON rather than .obo
-------------------------------------
Three reasons, in order of weight:

1. It parses. The `.obo` serialisation goes through fastobo, which rejects the
   current ENVO release outright.
2. It carries **synonym scope** — `hasExactSynonym` versus `hasBroadSynonym` /
   `hasNarrowSynonym` / `hasRelatedSynonym`. That distinction is load-bearing
   here: treating a BROAD synonym as an exact alias is precisely the hypernym
   merge ("wolf" onto "canid") this whole design exists to prevent. ENVO alone
   ships 551 broad and 486 narrow synonyms that must not be matched as equals.
3. It is stdlib `json`, so the required path gains no parser dependency.

Nothing here runs at match time. Fetching is a build-machine operation; the
pipeline reads the compiled SQLite artifact and never touches the network.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Snapshots are large and re-fetchable, so they live outside git. The manifest
# beside them is small and IS tracked — it is the provenance record.
SNAPSHOT_DIR = Path("data/authorities")
MANIFEST_PATH = SNAPSHOT_DIR / "manifest.json"

# Compiled artifacts, one per group. Splitting them is forced by size: the
# ontologies together are 69 MB, but GBIF's backbone alone is 7.7M names and
# GeoNames 13.5M places, and a single file carrying all three lands near 4 GB.
# Since a given entity type routes to exactly one group, a collaborator who
# never grounds SPATIAL_ENTITY has no reason to hold GeoNames. So: the
# ontologies are required, taxa and places are opt-in, and the matcher reads
# whichever artifacts are present.
ARTIFACT_DIR = SNAPSHOT_DIR


def artifact_path(group: str) -> Path:
    return ARTIFACT_DIR / f"mobiko_{group}.sqlite"


# Kept for callers that just want the required one.
ARTIFACT_PATH = artifact_path("ontologies")


@dataclass(frozen=True)
class Authority:
    """One external vocabulary we can ground against.

    ``serves`` lists the canonicalised MoBiKo entity types this authority may
    answer for, and ``universal`` overrides it to mean "any type at all".

    The distinction that decides which an authority gets is **what kind of thing
    it contains**, and it was settled by measurement (7 Sep):

      * **Name authorities must be gated.** GBIF and GeoNames hold millions of
        proper names that collide with ordinary English. Ungated, `data` and
        `areas` resolve to genera, `large` to a butterfly, `extinct` to the
        Labrador Duck, and `SDG` to Sundargarh district. Worse, the collisions
        trigger the cross-authority rule and destroy 46 *correct* links —
        `erosion`, `mammal`, `lake`, `Argentina` — by making them ambiguous.
      * **Concept ontologies can be universal.** ENVO and PATO hold concepts
        rather than names, so a spurious match is rare and the ambiguity rules
        catch it. Opening them to every type gained 51 links, lost **zero**,
        added **zero** ambiguity, and took `unrouted` from 647 mentions to 0.

    ``serves`` is kept on the universal authorities as documentation of the
    types they were designed around; it no longer restricts them.

    ``version`` is the pinned release. Changing it is how the vocabulary is
    upgraded, and doing so invalidates the compiled artifact.
    """

    key: str
    name: str
    url: str
    version: str
    fmt: str                      # "obograph" | "gbif_dwca" | "geonames_dump"
    group: str                    # which compiled artifact this lands in
    filename: str
    serves: tuple                 # canonicalised MoBiKo entity types
    licence: str
    size_hint: str
    # GO ships three ontologies in one file; only biological_process is relevant
    # to BIOTIC_PROCESS. None means "take everything".
    namespace_filter: Optional[str] = None
    universal: bool = False
    notes: str = ""

    @property
    def path(self) -> Path:
        return SNAPSHOT_DIR / self.filename


# ── The authorities ──────────────────────────────────────────────
#
# Ordered small-to-large deliberately: the three ontologies are tens of MB and
# prove the fetch->compile path end to end in minutes. GBIF and GeoNames are
# each >1GB and are fetched only once that path is known to work.

ENVO_VERSION = "v2026-06-26"
PATO_VERSION = "v2025-05-14"
GO_VERSION = "2026-08-05"
ECOCORE_VERSION = "v2026-08-31"
WDPA_VERSION = "Nov2026"
MESH_VERSION = "2026"
PCO_VERSION = "2021-05-03"        # last release; the repo has had none since
PO_VERSION = "v2026-01-09"
FLOPO_VERSION = "v2026-11-15"
PPO_VERSION = "v2026-05-05-1"
ENVTHES_VERSION = "v5.0.16"

# MeSH types MeSH may answer for if it is ever gated rather than universal (see
# its notes). Kept here so that switch is a one-word edit.
MESH_GATED_TYPES = ("CONCEPT",
                    "ABIOTIC_ENTITY", "ANTHROPOGENIC_ENTITY",
                    "ABIOTIC_PROCESS", "BIOTIC_PROCESS", "ANTHROPOGENIC_PROCESS",
                    "ABIOTIC_PROPERTY", "BIOTIC_PROPERTY", "ANTHROPOGENIC_PROPERTY",
                    "SPATIAL_PROPERTY", "QUALITATIVE_PROPERTY")

AUTHORITIES: Dict[str, Authority] = {
    a.key: a for a in [
        Authority(
            key="envo",
            universal=True,
            name="Environment Ontology",
            url=f"https://raw.githubusercontent.com/EnvironmentOntology/envo/{ENVO_VERSION}/envo.json",
            version=ENVO_VERSION,
            fmt="obograph",
            group="ontologies",
            filename="envo.json",
            serves=("ABIOTIC_ENTITY", "ABIOTIC_PROCESS", "ABIOTIC_PROPERTY",
                    "BIOTIC_ENTITY", "BIOTIC_PROCESS", "BIOTIC_PROPERTY",
                    "ANTHROPOGENIC_ENTITY", "ANTHROPOGENIC_PROCESS",
                    "ANTHROPOGENIC_PROPERTY"),
            licence="CC BY 4.0",
            size_hint="~7 MB",
            notes="The widest-coverage authority for this corpus: most mentions "
                  "are generic environmental terms, not taxa. Note it INLINES "
                  "imported terms from CHEBI, PATO, UBERON and others, so the "
                  "compiler assigns source from each term's own URI prefix "
                  "rather than from the file it arrived in.",
        ),
        Authority(
            key="pato",
            universal=True,
            name="Phenotype And Trait Ontology",
            url=f"https://raw.githubusercontent.com/pato-ontology/pato/{PATO_VERSION}/pato.json",
            version=PATO_VERSION,
            fmt="obograph",
            group="ontologies",
            filename="pato.json",
            serves=("ABIOTIC_PROPERTY", "BIOTIC_PROPERTY",
                    "ANTHROPOGENIC_PROPERTY", "SPATIAL_PROPERTY",
                    "QUALITATIVE_PROPERTY"),
            licence="CC BY 3.0",
            size_hint="~3 MB",
            notes="Qualities and traits. Covers the PROPERTY half of the schema, "
                  "which ENVO handles only patchily.",
        ),
        Authority(
            key="go_bp",
            name="Gene Ontology (biological process)",
            url=f"https://release.geneontology.org/{GO_VERSION}/ontology/go-basic.json",
            version=GO_VERSION,
            fmt="obograph",
            group="ontologies",
            filename="go-basic.json",
            serves=("BIOTIC_PROCESS",),
            licence="CC BY 4.0",
            size_hint="~110 MB",
            namespace_filter="biological_process",
            notes="go-basic is the release carrying only is_a/part_of, which is "
                  "what we want; the full GO adds relation types we do not use. "
                  "GO's PURL serves an unpinned 'current', so this points at the "
                  "dated release archive instead.",
        ),
        Authority(
            key="ecocore",
            name="Ecological Core Ontology",
            url=f"https://raw.githubusercontent.com/EcologicalSemantics/ecocore/{ECOCORE_VERSION}/ecocore.json",
            version=ECOCORE_VERSION,
            fmt="obograph",
            group="ontologies",
            filename="ecocore.json",
            serves=("BIOTIC_ENTITY", "BIOTIC_PROCESS", "BIOTIC_PROPERTY"),
            licence="CC BY 4.0",
            size_hint="~10 MB",
            notes="Ecological roles and trophic vocabulary. Added because ENVO, "
                  "PATO and GO between them cover the physical environment well "
                  "and ecology barely at all: ecocore is where 'predator' lives "
                  "(11 occurrences in the gold), though it still does not carry "
                  "'biodiversity', 'species richness', 'diversity' or "
                  "'abundance' — see the coverage note in the plan.",
        ),
        Authority(
            key="gbif",
            name="GBIF Backbone Taxonomy",
            url="https://hosted-datasets.gbif.org/datasets/backbone/current/backbone.zip",
            version="current",
            fmt="gbif_dwca",
            group="gbif",
            filename="gbif-backbone.zip",
            serves=("BIOTIC_ENTITY",),
            licence="CC BY 4.0",
            size_hint=">1 GB — confirm before fetching",
            notes="Taxon.tsv plus VernacularName.tsv. The vernacular file is what "
                  "makes 'Bornean Colugo' and 'Galeopterus variegatus' land on "
                  "one URI, i.e. it IS the de-duplication, not a nicety. GBIF "
                  "publishes no dated backbone URL, so the sha256 of the "
                  "snapshot is the only version this one has.",
        ),
        Authority(
            key="geonames",
            name="GeoNames",
            url="https://download.geonames.org/export/dump/allCountries.zip",
            version="current",
            fmt="geonames_dump",
            group="geonames",
            filename="geonames-allCountries.zip",
            serves=("SPATIAL_ENTITY",),
            licence="CC BY 4.0",
            size_hint=">1 GB uncompressed — confirm before fetching",
            notes="Filter to feature classes T (mountains), L (parks/areas), "
                  "H (water) and A (admin). Shipping all 12M rows would dwarf "
                  "everything else in the artifact for no gain on this corpus. "
                  "Like GBIF, versioned only by snapshot hash.",
        ),
        Authority(
            key="wdpa",
            name="World Database on Protected Areas (Protected Planet)",
            url=f"https://d1gam3xoknrgr2.cloudfront.net/current/WDPA_{WDPA_VERSION}_Public_csv.zip",
            version=WDPA_VERSION,
            fmt="wdpa_csv",
            group="wdpa",
            filename=f"WDPA_{WDPA_VERSION}_Public_csv.zip",
            serves=("SPATIAL_ENTITY",),
            licence="WDPA terms of use: non-commercial use, no redistribution of "
                    "the data, cite UNEP-WCMC and IUCN (Protected Planet)",
            size_hint="~29 MB zipped",
            notes="Protected areas, which GeoNames mostly lacks (Kilimanjaro "
                  "National Park, Bidoup-Nui Ba). Indexed only under FULL "
                  "names (\"Monduli\" + designation \"Forest Reserve\"): WDPA "
                  "has reserves called Africa, Peru and Colorado, so bare names "
                  "would hijack country and region mentions. Consulted only "
                  "when GeoNames has no candidate (match.FALLBACK_SOURCES). "
                  "Published monthly; the public URL serves the current month "
                  "only, so the snapshot file is the version record.",
        ),
        Authority(
            key="gmba",
            name="GMBA Mountain Inventory v2.0 (standard)",
            url="https://data.earthenv.org/mountains/standard/GMBA_Inventory_v2.0_standard.zip",
            version="v2.0",
            fmt="gmba_dbf",
            group="gmba",
            filename="GMBA_Inventory_v2.0_standard.zip",
            serves=("SPATIAL_ENTITY",),
            licence="CC BY 4.0 (cite Snethlage et al. 2022, Sci Data 9:139)",
            size_hint="~186 MB zipped",
            notes="Mountain ranges with a hierarchy (Udzungwa > Eastern Arc "
                  "Mountains > East African Highlands > Africa). Only ranges, "
                  "sub-ranges, plateaus, single-peak areas and escarpments are "
                  "linkable: its continent, island and archipelago entries mean "
                  "'the mountains of Africa', not Africa. Every entry is kept as a "
                  "concept so parents can be named. Consulted only when GeoNames "
                  "has no candidate; a GeoNames mountain also gets its GMBA entry "
                  "as a crosswalk (resolve_corpus).",
        ),
        Authority(
            key="mesh",
            universal=True,
            name="Medical Subject Headings (NLM), descriptors",
            url=f"https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc{MESH_VERSION}.gz",
            version=MESH_VERSION,
            fmt="mesh_xml",
            group="mesh",
            # NLM serves the .gz with Content-Encoding: gzip, so the download
            # arrives decompressed; the snapshot is the XML itself.
            filename=f"desc{MESH_VERSION}.xml",
            serves=MESH_GATED_TYPES,
            licence="NLM Terms and Conditions (free use; acknowledge NLM as the "
                    "source, state that the data were modified, no implied NLM "
                    "endorsement): https://www.nlm.nih.gov/databases/download/"
                    "terms_and_conditions.html",
            size_hint="~17 MB on the wire, ~313 MB as XML",
            notes="Descriptors only (no supplementary concepts), and only those "
                  "with a tree number outside B (Organisms, GBIF's job), Z "
                  "(Geographicals, GeoNames/GMBA/WDPA's job) and V, M, F, L, H02 "
                  "(measured to produce only wrong links on this corpus; see "
                  "compile_db.MESH_EXCLUDED_BRANCHES). Fills concepts the "
                  "OBO ontologies lack: Biodiversity, Altitude, Climate Change, "
                  "Ecosystem. A FALLBACK (match.FALLBACK_SOURCES): consulted only "
                  "when no other authority has a candidate, because the matcher "
                  "marks a mention answered by two authorities as ambiguous, so an "
                  "equal MeSH would have unlinked every term it shares with ENVO "
                  "or PATO. Terms of a descriptor's preferred concept are exact "
                  "synonyms; its other concepts carry NLM's own NRW/BRD/REL "
                  "relation as narrow/broad/related, which are never matched.",
        ),
        Authority(
            key="pco",
            universal=True,
            name="Population and Community Ontology",
            url=f"https://raw.githubusercontent.com/PopulationAndCommunityOntology/pco/{PCO_VERSION}/pco.owl",
            version=PCO_VERSION,
            fmt="obo_owl",
            group="extensions",
            filename="pco.owl",
            serves=("BIOTIC_ENTITY", "BIOTIC_PROPERTY", "BIOTIC_PROCESS"),
            licence="CC0 1.0 (declared in the release)",
            size_hint="~1 MB",
            notes="Populations, communities and their qualities. Tier 'extensions' "
                  "(match.GROUP_TIERS): consulted after the core ontologies.",
        ),
        Authority(
            key="po",
            universal=True,
            name="Plant Ontology",
            url=f"https://raw.githubusercontent.com/Planteome/plant-ontology/{PO_VERSION}/po.owl",
            version=PO_VERSION,
            fmt="obo_owl",
            group="extensions",
            filename="po.owl",
            serves=("BIOTIC_ENTITY",),
            licence="CC BY 4.0",
            size_hint="~10 MB",
            notes="Plant anatomy and development stages (bark, trunk, leaf). ENVO "
                  "already inlines some PO terms; those keep their PO URI, so the "
                  "two copies are one concept, not a tie.",
        ),
        Authority(
            key="flopo",
            universal=True,
            name="Flora Phenotype Ontology",
            url=f"https://github.com/flora-phenotype-ontology/flopoontology/releases/download/{FLOPO_VERSION}/flopo.owl",
            version=FLOPO_VERSION,
            fmt="obo_owl",
            group="extensions",
            filename="flopo.owl",
            serves=("BIOTIC_PROPERTY",),
            licence="CC0 1.0 (declared in the release)",
            size_hint="~40 MB",
            notes="Plant traits from floras. Released almost daily, so the pin "
                  "matters more here than anywhere else.",
        ),
        Authority(
            key="ppo",
            universal=True,
            name="Plant Phenology Ontology",
            url=f"https://raw.githubusercontent.com/PlantPhenoOntology/ppo/{PPO_VERSION}/ppo.owl",
            version=PPO_VERSION,
            fmt="obo_owl",
            group="extensions",
            filename="ppo.owl",
            serves=("BIOTIC_PROCESS", "BIOTIC_PROPERTY"),
            licence="unspecified (the release declares ppo.owl#Unspecified); "
                    "ask the maintainers before redistributing",
            size_hint="~1 MB",
            notes="Flowering, fruiting, leaf-out as observable plant traits.",
        ),
        Authority(
            key="envthes",
            universal=True,
            name="EnvThes (LTER-Europe environmental thesaurus)",
            url=f"https://raw.githubusercontent.com/LTER-Europe/EnvThes/{ENVTHES_VERSION}/EnvThes.csv",
            version=ENVTHES_VERSION,
            fmt="envthes_csv",
            group="envthes",
            filename=f"EnvThes-{ENVTHES_VERSION}.csv",
            serves=("ABIOTIC_PROPERTY", "BIOTIC_PROPERTY", "ABIOTIC_PROCESS",
                    "BIOTIC_PROCESS"),
            licence="CC BY 4.0",
            size_hint="~2 MB",
            notes="Ecological measurement and monitoring terms (DEIMS-SDR keywords). "
                  "Read from the repository's CSV export, which is the TTL in table "
                  "form, so no RDF parser is needed. Concepts with "
                  "dct:isReplacedBy are obsolete. Tier 'envthes'.",
        ),
        Authority(
            key="agrovoc",
            universal=True,
            name="AGROVOC (FAO)",
            url="https://agrovoc.fao.org/latestAgrovoc/agrovoc_core.nt.zip",
            version="current",
            fmt="skos_nt_zip",
            group="agrovoc",
            filename="agrovoc_core.nt.zip",
            serves=("ANTHROPOGENIC_ENTITY", "ANTHROPOGENIC_PROCESS",
                    "ANTHROPOGENIC_PROPERTY", "ABIOTIC_ENTITY", "BIOTIC_PROPERTY"),
            licence="CC BY 4.0 (FAO)",
            size_hint="~74 MB zipped",
            notes="Agriculture, land use, forestry, fisheries. English labels only. "
                  "FAO publishes no dated URL, so the snapshot hash is the version. "
                  "Tier 'agrovoc', after EnvThes: EnvThes maps many of its concepts "
                  "to AGROVOC, and the two answering together would otherwise be "
                  "a tie.",
        ),
    ]
}

# Small enough to fetch without asking; see the module docstring on ordering.
SMALL_KEYS = ("envo", "pato", "go_bp", "ecocore", "mesh", "pco", "po", "flopo",
              "ppo", "envthes", "agrovoc")

# group -> the authority keys compiled into it
GROUPS: Dict[str, tuple] = {
    "ontologies": ("envo", "pato", "go_bp", "ecocore"),
    "gbif": ("gbif",),
    "geonames": ("geonames",),
    "wdpa": ("wdpa",),
    "gmba": ("gmba",),
    "mesh": ("mesh",),
    "extensions": ("pco", "po", "flopo", "ppo"),
    "envthes": ("envthes",),
    "agrovoc": ("agrovoc",),
}
# wdpa is small but opt-in for its licence: it may not be redistributed.
LARGE_KEYS = ("gbif", "geonames", "wdpa", "gmba")


# ── hashing and versions ─────────────────────────────────────────

def file_sha256(path: Path, _chunk: int = 1 << 20) -> Optional[str]:
    """Hash a snapshot. Chunked because these files do not fit comfortably in RAM.

    Mirrors ``multi_agent_annotation_ag2._file_sha256`` in intent — tie a result
    to exact bytes rather than to a path that may be overwritten later.
    """
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(_chunk), b""):
                h.update(block)
        return h.hexdigest()
    except Exception as exc:
        logger.warning("could not hash %s: %s", path, exc)
        return None


def payload_version(auth: Authority) -> Optional[str]:
    """The version the downloaded bytes claim for themselves.

    Read back out of the file rather than trusted from the registry, so a
    mis-pinned URL is caught: if ``Authority.version`` says v2026-06-26 and the
    payload says something else, the two disagree in the manifest instead of
    agreeing by assertion. Returns None when unavailable, which is recorded as
    None — an unknown version must be VISIBLE, not indistinguishable from a
    field nobody wrote.
    """
    if auth.fmt != "obograph":
        return None
    try:
        with auth.path.open("r", encoding="utf-8") as fh:
            doc = json.load(fh)
        graphs = doc.get("graphs") or []
        if not graphs:
            return None
        return ((graphs[0].get("meta") or {}).get("version")) or None
    except Exception as exc:
        logger.warning("could not read version from %s: %s", auth.path, exc)
        return None


# ── manifest ─────────────────────────────────────────────────────

@dataclass
class SnapshotRecord:
    key: str
    url: str
    filename: str
    pinned_version: str
    payload_version: Optional[str]
    fetched_at: str
    bytes: int
    sha256: Optional[str]
    licence: str


def record_snapshot(auth: Authority) -> SnapshotRecord:
    """Build the provenance record for an already-downloaded snapshot."""
    path = auth.path
    return SnapshotRecord(
        key=auth.key,
        url=auth.url,
        filename=auth.filename,
        pinned_version=auth.version,
        payload_version=payload_version(auth),
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        bytes=path.stat().st_size if path.exists() else 0,
        sha256=file_sha256(path),
        licence=auth.licence,
    )


def load_manifest(path: Path = MANIFEST_PATH) -> Dict[str, dict]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("manifest at %s unreadable (%s); treating as empty", path, exc)
        return {}


def update_manifest(record: SnapshotRecord, path: Path = MANIFEST_PATH) -> None:
    """Merge one record in, leaving the other authorities' entries alone.

    Merge rather than overwrite so fetching ENVO alone does not erase the
    provenance of a GBIF snapshot that took an hour to download.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(path)
    manifest[record.key] = asdict(record)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def manifest_provenance(keys: Optional[List[str]] = None,
                        path: Path = MANIFEST_PATH) -> Dict[str, dict]:
    """The subset of the manifest to stamp into a run's ``run_meta``.

    Authorities missing from the manifest appear with nulls rather than being
    omitted: "we did not use ENVO" and "we used an ENVO we cannot name" must not
    look the same in a result file.
    """
    manifest = load_manifest(path)
    wanted = keys if keys is not None else list(AUTHORITIES)
    return {
        k: {
            "pinned_version": (manifest.get(k) or {}).get("pinned_version"),
            "payload_version": (manifest.get(k) or {}).get("payload_version"),
            "sha256": (manifest.get(k) or {}).get("sha256"),
        }
        for k in wanted
    }


# Marker written into ``source_serves`` for a universal authority.
UNIVERSAL_TYPE = "*"


def authorities_for(entity_type: str) -> List[Authority]:
    """Which authorities may answer for a canonicalised entity type.

    Callers pass a type already through ``label_norm.canonicalize_entity_type``.
    An unknown type returns [] — nothing is grounded, which is the safe outcome:
    a mention we cannot route is a NIL, not a guess.
    """
    et = re.sub(r"[\s_]+", "_", (entity_type or "").strip().upper())
    return [a for a in AUTHORITIES.values() if a.universal or et in a.serves]
