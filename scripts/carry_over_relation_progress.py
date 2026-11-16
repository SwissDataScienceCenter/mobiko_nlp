#!/usr/bin/env python3
"""Carry annotators' finished work over to a new relation-input file.

The relation page keeps each annotator's progress in
    <RE_SAVE_DIR>/<uploaded file stem>_triplet/<username>/
so uploading a file under a NEW name starts everyone from scratch. This script
builds that folder for the new file from the folder of the old one, so each
annotator sees what they already did.

Only the sentences an annotator actually worked on are carried over: confirmed,
commented, flagged uncertain, or with entities/relations that differ from the
old file. Every other sentence is left as an empty record, which the page's
restore skips, so the NEW file's annotations show there. Copying the old
snapshots as they are would do the opposite: they hold all sentences, including
the untouched model suggestions of the old file, and those would replace the new
file's annotations everywhere.

Sentence identity is (doc_id, position) and the text must be identical in the
old file, the saved snapshot and the new file; the script stops otherwise.
Entity types are canonicalised to the current underscore spelling.

The old folder is only read. The new per-user folder must not exist yet (or be
empty), so work already started on the new file is never overwritten.

    python scripts/carry_over_relation_progress.py \\
        --old-file  data/aug_runs/second_iteration_relation_input_coref.json \\
        --old-dir   data/aug_runs/second_iteration_relation_input_coref_triplet \\
        --new-file  data/aug_runs/second_iteration_solo_deepseek41_relation_input_coref_props.json \\
        --users Davnah Mark
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

FLAGS = ("confirmed", "uncertain")


def canon_type(t):
    if not isinstance(t, str):
        return t
    return re.sub(r"[\s_]+", "_", t.strip()).upper()


def safe_dirname(name: str) -> str:
    """Same as the page's _safe_dirname_re."""
    stem = os.path.splitext(os.path.basename(name))[0]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "re_upload"


def span_sig(s: Dict) -> Tuple:
    return (s.get("start_char"), s.get("end_char"), canon_type(s.get("type")),
            s.get("text"))


def rel_sig(r: Dict) -> Tuple:
    def ep(x):
        x = x or {}
        return (canon_type(x.get("type")), x.get("text"))
    return (ep(r.get("e1")), r.get("relation"), ep(r.get("e2")),
            r.get("property") or "")


def load_doc_list(path: Path) -> List[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [data] if isinstance(data, dict) else data


def by_key(docs: List[dict]) -> Dict[Tuple[str, int], dict]:
    return {(d["doc_id"], i): s for d in docs for i, s in enumerate(d["sentences"])}


def head_snapshot(user_dir: Path) -> Tuple[str, Path, dict]:
    """The one snapshot no other run was built from (the page's 'head')."""
    idx_path = user_dir / "re_runs.json"
    runs = json.loads(idx_path.read_text())["runs"] if idx_path.exists() else {}
    merged = {p for e in runs.values() for p in (e.get("parents") or [])}
    snaps = sorted(f for f in os.listdir(user_dir)
                   if re.match(r"re_\d{8}-\d{6}-.+\.jsonl$", f)
                   and (user_dir / f).stat().st_size > 0)
    heads = [f for f in snaps if f[3:-6] not in merged]
    if len(heads) != 1:
        sys.exit(f"{user_dir}: expected exactly one head snapshot, found {heads}. "
                 f"Open the old file once on the page to consolidate, then rerun.")
    run_id = heads[0][3:-6]
    latest = user_dir / "re_latest.jsonl"
    if latest.exists() and latest.read_bytes() != (user_dir / heads[0]).read_bytes():
        sys.exit(f"{user_dir}: re_latest.jsonl differs from the head snapshot "
                 f"{heads[0]}; resolve by hand.")
    return run_id, user_dir / heads[0], runs.get(run_id, {})


def touched_reasons(saved: dict, seed: dict) -> List[str]:
    why = [f for f in FLAGS if saved.get(f)]
    if (saved.get("comment") or "").strip():
        why.append("comment")
    if set(map(span_sig, saved.get("spans") or [])) != set(map(span_sig, seed.get("spans") or [])):
        why.append("entities")
    if set(map(rel_sig, saved.get("relations") or [])) != set(map(rel_sig, seed.get("relations") or [])):
        why.append("relations")
    return why


def canonicalised(sent: dict) -> dict:
    out = json.loads(json.dumps(sent))
    for sp in out.get("spans") or []:
        sp["type"] = canon_type(sp.get("type"))
        if isinstance(sp.get("original"), dict):
            sp["original"]["type"] = canon_type(sp["original"].get("type"))
    for r in out.get("relations") or []:
        for side in ("e1", "e2"):
            if isinstance(r.get(side), dict) and "type" in r[side]:
                r[side]["type"] = canon_type(r[side]["type"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--old-file", type=Path, required=True,
                    help="the file the annotators uploaded before")
    ap.add_argument("--old-dir", type=Path, required=True,
                    help="its progress folder (<stem>_triplet), one subfolder per user")
    ap.add_argument("--new-file", type=Path, required=True)
    ap.add_argument("--save-root", type=Path, default=None,
                    help="where the page keeps progress folders (default: next to --old-dir)")
    ap.add_argument("--mode", default="triplet", choices=["triplet", "relation"])
    ap.add_argument("--users", nargs="+", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    old_docs, new_docs = load_doc_list(args.old_file), load_doc_list(args.new_file)
    seed, new = by_key(old_docs), by_key(new_docs)
    save_root = args.save_root or args.old_dir.parent
    out_root = save_root / f"{safe_dirname(args.new_file.name)}_{args.mode}"
    for k in seed.keys() | new.keys():
        if k not in seed or k not in new or seed[k]["text"] != new[k]["text"]:
            sys.exit(f"old and new file differ at {k}; sentences must match one to one.")

    for user in args.users:
        user_dir = args.old_dir / user
        run_id, snap, entry = head_snapshot(user_dir)
        saved: Dict[Tuple[str, int], dict] = {}
        for line in snap.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                for i, s in enumerate(rec.get("sentences") or []):
                    saved[(rec["doc_id"], i)] = s

        carried: Dict[Tuple[str, int], dict] = {}
        reasons: Dict[Tuple[str, int], List[str]] = {}
        for k, s in saved.items():
            if k not in seed or s.get("text") != seed[k]["text"]:
                sys.exit(f"{snap}: sentence {k} does not match the old file.")
            why = touched_reasons(s, seed[k])
            if why:
                carried[k], reasons[k] = canonicalised(s), why

        lines = []
        for d in new_docs:
            sents = [carried.get((d["doc_id"], i), {}) for i in range(len(d["sentences"]))]
            lines.append(json.dumps({"doc_id": d["doc_id"], "sentences": sents},
                                    ensure_ascii=False))
        n_rel = sum(len(s.get("relations") or []) for s in carried.values())
        no_rel = sorted(k for k, s in carried.items() if not s.get("relations"))
        print(f"{user}: head {snap.name}; carrying {len(carried)} sentence(s), "
              f"{n_rel} relation(s), "
              f"{sum('confirmed' in r for r in reasons.values())} confirmed")
        for k in sorted(carried):
            print(f"    {k[0]} #{k[1] + 1}: {', '.join(reasons[k])}")
        if no_rel:
            # Every triplet rejected. Page images before 62.0 refill such a
            # sentence from the uploaded file; 62.0 keeps it empty.
            print("    no relations kept (all rejected; needs page image >= 62.0): "
                  + ", ".join(f"{d} #{i + 1}" for d, i in no_rel))

        out_dir = out_root / safe_dirname(user)
        if args.dry_run:
            print(f"    (dry run) would write {out_dir}")
            continue
        if out_dir.exists() and any(out_dir.iterdir()):
            sys.exit(f"{out_dir} already has progress on the new file; not overwriting.")
        out_dir.mkdir(parents=True, exist_ok=True)
        new_run = (datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-"
                   + uuid.uuid4().hex[:6])
        (out_dir / f"re_{new_run}.jsonl").write_text("\n".join(lines) + "\n",
                                                     encoding="utf-8")
        index_entry = {
            "parents": [],
            "annotator": user,
            "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "relations": n_rel,
            "carried_from": {"file": args.old_file.name, "dir": str(user_dir),
                             "run": run_id, "sentences": len(carried)},
        }
        if entry.get("last_key"):
            index_entry["last_key"] = entry["last_key"]
        (out_dir / "re_runs.json").write_text(
            json.dumps({"runs": {new_run: index_entry}}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        print(f"    -> {out_dir}")


if __name__ == "__main__":
    main()
