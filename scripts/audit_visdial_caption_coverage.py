"""Read-only caption coverage audit against the frozen VisDial 50K corpus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Experiments.benchmark_protocol import image_key, load_track


TABLES = {
    "VisDialCLIPCapDial": "caption",
    "VisDialSigLIPCapDial": "caption",
    "VisDialTargetAnnotations": "base_caption",
}


def numeric_id(value):
    if isinstance(value, bool) or value is None:
        return None
    text = str(value).strip()
    return str(int(text)) if re.fullmatch(r"[0-9]+", text) else None


def identify_row(row):
    """Match known filename aliases; do not extract arbitrary embedded digits."""
    stored_id = numeric_id(row.get("image_id"))
    path = str(row.get("image_path") or "").strip().replace("\\", "/")
    path_id = numeric_id(image_key(path, "visdial")) if path else None
    if stored_id and path_id and stored_id != path_id:
        return None, "conflicting_id_and_path"
    if path_id:
        return path_id, "filename_identity"
    if stored_id:
        return stored_id, "id_only_unverified_path"
    return None, "unrecognized_identity"


def caption_status(value):
    if value is None:
        return "null"
    if not isinstance(value, str):
        return "non_text"
    return "nonempty" if value.strip() else "blank"


class CaptionAudit:
    def __init__(self, gallery_paths, samples):
        self.paths = {image_key(path, "visdial"): path for path in gallery_paths}
        if len(self.paths) != len(gallery_paths):
            raise ValueError("Duplicate gallery image identities")
        self.targets = {sample["image_id"] for sample in samples}
        if not self.targets <= self.paths.keys():
            raise ValueError("Target outside gallery")
        self.official_captions = {}
        for sample in samples:
            self.official_captions.setdefault(sample["image_id"], set()).add(sample["base_caption"])
        self.entries = {}
        self.groups = {}
        self.row_counts = Counter()
        self.identity_counts = Counter()
        self.caption_counts = Counter()
        self.declared_sources = Counter()
        self.problem_examples = []
        self.fingerprint = hashlib.sha256()

    @staticmethod
    def _record(entries, key, row, match_kind):
        entry = entries.setdefault(key, {"rows": 0, "captions": set(), "statuses": Counter(),
                                         "filename_verified": False, "exact_path": False})
        entry["rows"] += 1
        caption = row.get("caption")
        status = caption_status(caption)
        entry["statuses"][status] += 1
        if status == "nonempty":
            entry["captions"].add(caption)
        entry["filename_verified"] |= match_kind == "filename_identity"

    def add(self, row):
        self.fingerprint.update((json.dumps(row, sort_keys=True, ensure_ascii=True, default=str) + "\n").encode())
        self.row_counts["total"] += 1
        self.caption_counts[caption_status(row.get("caption"))] += 1
        group_key = (row.get("mode"), row.get("model_name"))
        group = self.groups.setdefault(group_key, {"rows": 0, "entries": {}})
        group["rows"] += 1
        if row.get("source") is not None:
            self.declared_sources[str(row["source"])] += 1
        key, match_kind = identify_row(row)
        self.identity_counts[match_kind] += 1
        if key is None:
            self.row_counts["unusable_identity"] += 1
            if len(self.problem_examples) < 20:
                self.problem_examples.append({"row_id": row.get("ID"), "image_id": row.get("image_id"),
                                              "image_path": row.get("image_path"), "reason": match_kind})
            return
        if key not in self.paths:
            self.row_counts["outside_gallery"] += 1
            return
        self.row_counts["in_gallery"] += 1
        self._record(self.entries, key, row, match_kind)
        self._record(group["entries"], key, row, match_kind)
        exact_path = str(row.get("image_path") or "").strip().replace("\\", "/") == self.paths[key]
        self.entries[key]["exact_path"] |= exact_path
        group["entries"][key]["exact_path"] |= exact_path

    def summarize(self, keys, entries=None):
        entries = self.entries if entries is None else entries
        result = Counter({name: 0 for name in (
            "expected_images", "images_with_record", "images_with_nonempty_caption",
            "missing_record_images", "record_but_no_nonempty_caption_images",
            "images_without_nonempty_caption", "duplicate_row_images", "different_caption_images",
            "images_with_null_or_blank_rows", "filename_identity_images", "id_only_images",
            "exact_manifest_path_images", "images_matching_official_q0_exactly",
        )})
        for key in keys:
            result["expected_images"] += 1
            entry = entries.get(key)
            if entry is None:
                result["missing_record_images"] += 1
                result["images_without_nonempty_caption"] += 1
                continue
            result["images_with_record"] += 1
            has_caption = bool(entry["captions"])
            result["images_with_nonempty_caption"] += has_caption
            result["record_but_no_nonempty_caption_images"] += not has_caption
            result["images_without_nonempty_caption"] += not has_caption
            result["duplicate_row_images"] += entry["rows"] > 1
            result["different_caption_images"] += len(entry["captions"]) > 1
            result["images_with_null_or_blank_rows"] += any(
                entry["statuses"][status] for status in ("null", "blank", "non_text"))
            result["filename_identity_images"] += entry["filename_verified"]
            result["id_only_images"] += not entry["filename_verified"]
            result["exact_manifest_path_images"] += entry["exact_path"]
            result["images_matching_official_q0_exactly"] += bool(
                entry["captions"] & self.official_captions.get(key, set()))
        return dict(result)

    def report(self):
        cohorts = {"all": list(self.paths), "targets": list(self.targets),
                   "distractors": [key for key in self.paths if key not in self.targets]}
        return {
            "row_counts": dict(self.row_counts), "all_row_caption_statuses": dict(self.caption_counts),
            "identity_match_counts": dict(self.identity_counts),
            "cohorts": {name: self.summarize(keys) for name, keys in cohorts.items()},
            "mode_model_groups": [
                {"mode": mode, "embedding_model_name": model, "rows": value["rows"],
                 "cohorts": {name: self.summarize(keys, value["entries"]) for name, keys in cohorts.items()}}
                for (mode, model), value in sorted(self.groups.items(), key=lambda pair: str(pair[0]))
            ],
            "declared_source_values_not_independently_verified": dict(self.declared_sources),
            "identity_problem_examples": self.problem_examples,
            "selected_metadata_rows_sha256": self.fingerprint.hexdigest(),
            "independent_caption_generation_verified": False,
            "caption_generator_checkpoint_verified": False,
        }


def read_database(url, benchmark, timeout_seconds=120):
    from sqlalchemy import column, create_engine, inspect, select, table, text

    if url.get_backend_name() != "postgresql":
        raise ValueError("This audit requires PostgreSQL read-only transaction support")
    engine = create_engine(url, connect_args={"connect_timeout": 5}, echo=False)
    results, audits = {}, {}
    try:
        with engine.connect() as conn:
            with conn.begin():
                conn.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                conn.exec_driver_sql(f"SET LOCAL statement_timeout = {int(timeout_seconds) * 1000}")
                conn.exec_driver_sql("SET LOCAL lock_timeout = 5000")
                identity = dict(conn.execute(text(
                    "SELECT current_database() AS database, inet_server_addr()::text AS server_address, "
                    "inet_server_port() AS server_port, current_setting('transaction_read_only') AS read_only, "
                    "current_setting('transaction_isolation') AS isolation_level"
                )).mappings().one())
                if identity["read_only"] != "on":
                    raise RuntimeError("Database transaction is not read-only")
                related_databases = conn.execute(text(
                    "SELECT datname FROM pg_database WHERE datname IN ('RAGInteractIR', 'RetrievalSystemTraffic') "
                    "ORDER BY datname"
                )).scalars().all()
                inspector = inspect(conn)
                available = set(inspector.get_table_names(schema="public"))
                for name, caption_column in TABLES.items():
                    if name not in available:
                        results[name] = {"status": "table_absent_in_this_database"}
                        continue
                    columns = {item["name"] for item in inspector.get_columns(name, schema="public")}
                    if caption_column not in columns or not {"image_id", "image_path"} & columns:
                        results[name] = {"status": "unsupported_schema", "columns": sorted(columns)}
                        continue
                    selected_names = [key for key in (
                        "ID", "image_id", "image_path", caption_column, "mode", "split", "model_name", "source"
                    ) if key in columns]
                    source_table = table(name, *(column(key) for key in selected_names), schema="public")
                    statement = select(*(source_table.c[key] for key in selected_names))
                    if "ID" in columns:
                        statement = statement.order_by(source_table.c.ID)
                    else:
                        statement = statement.order_by(*(source_table.c[key] for key in selected_names))
                    audit = CaptionAudit(benchmark["gallery_paths"], benchmark["samples"])
                    print(f"Reading caption metadata only: public.{name}", flush=True)
                    result = conn.execute(statement.execution_options(stream_results=True))
                    try:
                        for source_row in result.mappings().yield_per(2000):
                            row = dict(source_row)
                            row["caption"] = row.pop(caption_column) if caption_column != "caption" else row["caption"]
                            if "mode" not in row:
                                row["mode"] = row.pop("split", None)
                            audit.add(row)
                    finally:
                        result.close()
                    results[name] = {"status": "audited", "caption_column": caption_column,
                                     "table_role": "annotation_not_embedding" if name == "VisDialTargetAnnotations"
                                     else "embedding_gallery", **audit.report()}
                    audits[name] = audit
                identity["configured_host"] = url.host
                identity["configured_port"] = url.port or 5432
                identity["related_database_names_present"] = related_databases
    finally:
        engine.dispose()
    return identity, results, audits


def write_reports(prefix, report, audits, benchmark):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with prefix.with_suffix(".json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=True, indent=2)
        stream.write("\n")
    names = list(audits)
    fields = ["image_id", "image_path", "role"]
    for name in names:
        fields += [f"{name}.{suffix}" for suffix in (
            "rows", "nonempty_caption_variants", "null_or_blank_rows", "filename_identity", "matches_q0_exactly")]
    targets = {sample["image_id"] for sample in benchmark["samples"]}
    with prefix.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for path in benchmark["gallery_paths"]:
            key = image_key(path, "visdial")
            row = {"image_id": key, "image_path": path, "role": "target" if key in targets else "distractor"}
            for name, audit in audits.items():
                entry = audit.entries.get(key)
                values = {
                    "rows": entry["rows"] if entry else 0,
                    "nonempty_caption_variants": len(entry["captions"]) if entry else 0,
                    "null_or_blank_rows": sum(entry["statuses"][status] for status in ("null", "blank", "non_text")) if entry else 0,
                    "filename_identity": int(entry["filename_verified"]) if entry else 0,
                    "matches_q0_exactly": int(bool(entry["captions"] & audit.official_captions.get(key, set()))) if entry else 0,
                }
                row.update({f"{name}.{suffix}": value for suffix, value in values.items()})
            writer.writerow(row)
    lines = ["# VisDial 50K Caption Coverage Audit", "", f"Database: `{report['database']['database']}`.",
             "Transaction: read-only, repeatable read. No embeddings, models, or images loaded.", "",
             "| Table | Cohort | Expected | Record present | Nonempty caption | No record | Record but empty |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, result in report["tables"].items():
        if result["status"] != "audited":
            lines += [f"| {name} | {result['status']} | - | - | - | - | - |"]
            continue
        for cohort, counts in result["cohorts"].items():
            lines.append(f"| {name} | {cohort} | {counts['expected_images']} | "
                         f"{counts['images_with_record']} | {counts['images_with_nonempty_caption']} | "
                         f"{counts['missing_record_images']} | {counts['record_but_no_nonempty_caption_images']} |")
    lines += ["", "Counts use recognized COCO/VisualDialog image identities, not only exact path strings.",
              "ID-only matches, duplicates, differing captions, and mode/model partitions are reported in JSON.",
              "Union coverage across modes/models does not certify one complete compatible embedding gallery.",
              "Caption presence does not prove independently generated descriptions or a VLM captioning job.",
              "An embedding model_name is not evidence of the caption-generator model.",
              "Exact equality to an official initial query records text overlap, not proof of causal provenance.",
              "This audit concerns the named database endpoint only; it does not certify another server's DB.", ""]
    prefix.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", help="Optional database override; credentials remain in ConfigDB/environment.")
    parser.add_argument("--output-prefix", type=Path,
                        default=PROJECT_ROOT / "results/protocol_v2/visdial_caption_audit")
    parser.add_argument("--statement-timeout-seconds", type=int, default=120)
    args = parser.parse_args(argv)
    if args.statement_timeout_seconds < 1:
        parser.error("Statement timeout must be positive")
    from sqlalchemy.engine import make_url
    from config import ConfigDB

    url = make_url(ConfigDB.SQLALCHEMY_DATABASE_URI)
    if args.database:
        url = url.set(database=args.database)
    benchmark = load_track("visdial_interactive_primary")
    try:
        identity, tables, audits = read_database(url, benchmark, args.statement_timeout_seconds)
    except Exception as exc:
        original = getattr(exc, "orig", exc)
        print(json.dumps({"audit_completed": False, "host": url.host, "database": url.database,
                          "error_type": type(original).__name__, "sqlstate": getattr(original, "pgcode", None),
                          "note": "No audit success reported; error text/connection URL omitted to protect credentials."}))
        return 1
    report = {
        "audit_completed": True, "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "database": identity,
        "benchmark": {key: benchmark["provenance"][key] for key in (
            "protocol_id", "track_id", "gallery_manifest", "query_manifest", "gallery_records_sha256",
            "query_records_sha256", "gallery_images", "distinct_target_images")},
        "tables": tables, "database_modified": False, "embeddings_loaded": False, "models_loaded": False,
        "independent_caption_generation_verified": False,
        "scope": "Configured database snapshot only; no other database/server or captioning history certified.",
    }
    write_reports(args.output_prefix, report, audits, benchmark)
    for name, result in tables.items():
        print(json.dumps({"table": name, "status": result["status"], "cohorts": result.get("cohorts")}, ensure_ascii=True))
    print(f"Reports: {args.output_prefix}.json / .csv / .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
