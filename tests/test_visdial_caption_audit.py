import csv
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from scripts.audit_visdial_caption_coverage import (
    CaptionAudit, caption_status, identify_row, main, numeric_id, read_database, write_reports,
)


class CaptionAuditTests(unittest.TestCase):
    def setUp(self):
        self.paths = [f"unlabeled2017/{key:012d}.jpg" for key in (1, 2, 3)]
        self.samples = [{"image_id": "1", "base_caption": "Official caption"}]
        self.audit = CaptionAudit(self.paths, self.samples)

    def row(self, key, caption, **extra):
        return {"ID": key, "image_id": str(key), "image_path": f"COCO_val2014_{key:012d}.jpg",
                "caption": caption, "mode": "val", **extra}

    def test_ids_and_recognized_aliases(self):
        for path in [self.paths[0], "VisualDialog_val2018_000000000001.jpg", r"F:\images\COCO_val2014_000000000001.jpg"]:
            self.assertEqual(identify_row({"image_id": "00001", "image_path": path}), ("1", "filename_identity"))
        self.assertIsNone(numeric_id(True))
        self.assertIsNone(numeric_id("1.0"))
        self.assertEqual(identify_row({"image_path": "unrelated1.jpg"}), (None, "unrecognized_identity"))

    def test_conflicting_identity_does_not_count_as_coverage(self):
        self.audit.add(self.row(1, "Caption", image_path="2.jpg"))
        self.assertEqual(self.audit.report()["cohorts"]["targets"]["missing_record_images"], 1)
        self.assertEqual(self.audit.row_counts["unusable_identity"], 1)

    def test_id_only_match_is_separately_reported(self):
        self.audit.add(self.row(1, "Caption", image_path="missing_unknown_filename.jpg"))
        counts = self.audit.summarize(["1"])
        self.assertEqual(counts["images_with_nonempty_caption"], 1)
        self.assertEqual(counts["id_only_images"], 1)
        self.assertEqual(counts["filename_identity_images"], 0)

    def test_missing_row_and_empty_caption_are_different(self):
        self.audit.add(self.row(1, "Official caption"))
        self.audit.add(self.row(2, " \n\t"))
        counts = self.audit.report()["cohorts"]["all"]
        self.assertEqual(counts["images_with_record"], 2)
        self.assertEqual(counts["images_with_nonempty_caption"], 1)
        self.assertEqual(counts["missing_record_images"], 1)
        self.assertEqual(counts["record_but_no_nonempty_caption_images"], 1)
        self.assertEqual(counts["images_without_nonempty_caption"], 2)

    def test_caption_statuses(self):
        for value, expected in [(None, "null"), ("\u00a0", "blank"), (5, "non_text"), ("A caption", "nonempty")]:
            self.assertEqual(caption_status(value), expected)

    def test_duplicates_and_different_captions_do_not_inflate_images(self):
        for caption in ["Official caption", None, "Another caption", "Official caption"]:
            self.audit.add(self.row(1, caption))
        counts = self.audit.summarize(["1"])
        self.assertEqual(counts["images_with_nonempty_caption"], 1)
        self.assertEqual(counts["duplicate_row_images"], 1)
        self.assertEqual(counts["different_caption_images"], 1)
        self.assertEqual(counts["images_with_null_or_blank_rows"], 1)
        self.assertEqual(counts["images_matching_official_q0_exactly"], 1)

    def test_cohorts_and_mode_model_partitions(self):
        self.audit.add(self.row(1, "Official caption", mode="val", model_name="model-a"))
        self.audit.add(self.row(2, "Second", mode="train", model_name="model-b"))
        self.audit.add(self.row(3, "Third", mode="train", model_name="model-b"))
        report = self.audit.report()
        self.assertEqual(report["cohorts"]["all"]["images_with_nonempty_caption"], 3)
        self.assertEqual(report["cohorts"]["targets"]["images_with_nonempty_caption"], 1)
        self.assertEqual(report["cohorts"]["distractors"]["images_with_nonempty_caption"], 2)
        self.assertTrue(all(group["cohorts"]["all"]["images_without_nonempty_caption"] > 0
                            for group in report["mode_model_groups"]))

    def test_non_gallery_rows_never_inflate_gallery_counts(self):
        self.audit.add(self.row(9999, "Outside"))
        self.assertEqual(self.audit.row_counts["outside_gallery"], 1)
        self.assertEqual(self.audit.summarize(["1", "2", "3"])["images_with_record"], 0)

    def test_exact_path_and_caption_overlap_are_separate_from_provenance(self):
        self.audit.add(self.row(1, "Official caption", image_path=self.paths[0], source="claimed_vlm"))
        report = self.audit.report()
        self.assertEqual(report["cohorts"]["targets"]["exact_manifest_path_images"], 1)
        self.assertFalse(report["independent_caption_generation_verified"])
        self.assertFalse(report["caption_generator_checkpoint_verified"])
        self.assertEqual(report["declared_source_values_not_independently_verified"], {"claimed_vlm": 1})

    def test_input_order_and_metadata_fingerprint(self):
        self.audit.add(self.row(1, "First"))
        other = CaptionAudit(self.paths, self.samples)
        other.add(self.row(1, "Changed"))
        self.assertNotEqual(self.audit.report()["selected_metadata_rows_sha256"], other.report()["selected_metadata_rows_sha256"])

    def test_exports_have_all_gallery_members_in_manifest_order(self):
        self.audit.add(self.row(1, "Official caption"))
        report = {"database": {"database": "test_db"},
                  "tables": {"VisDialCLIPCapDial": {"status": "audited", **self.audit.report()},
                             "VisDialSigLIPCapDial": {"status": "table_absent_in_this_database"}}}
        with tempfile.TemporaryDirectory() as folder:
            prefix = Path(folder) / "audit"
            write_reports(prefix, report, {"VisDialCLIPCapDial": self.audit},
                          {"gallery_paths": self.paths, "samples": self.samples})
            with prefix.with_suffix(".csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["image_id"] for row in rows], ["1", "2", "3"])
            self.assertEqual([row["role"] for row in rows], ["target", "distractor", "distractor"])
            self.assertEqual(rows[1]["VisDialCLIPCapDial.rows"], "0")
            self.assertEqual(json.loads(prefix.with_suffix(".json").read_text())["database"]["database"], "test_db")
            self.assertIn("not evidence", prefix.with_suffix(".md").read_text())

    def test_database_reader_uses_read_only_snapshot_and_never_selects_embeddings(self):
        from sqlalchemy.engine import make_url

        engine = MagicMock()
        conn = engine.connect.return_value.__enter__.return_value
        identity = Mock()
        identity.mappings.return_value.one.return_value = {"database": "test_db", "read_only": "on"}
        databases = Mock()
        databases.scalars.return_value.all.return_value = ["test_db"]
        rows = Mock()
        rows.mappings.return_value.yield_per.return_value = [self.row(1, "Official caption")]
        conn.execute.side_effect = [identity, databases, rows]
        inspector = Mock()
        inspector.get_table_names.return_value = ["VisDialCLIPCapDial"]
        inspector.get_columns.return_value = [{"name": key} for key in (
            "ID", "image_id", "image_path", "caption", "mode", "img_em", "cap_em")]
        with patch("sqlalchemy.create_engine", return_value=engine), patch("sqlalchemy.inspect", return_value=inspector):
            _, tables, _ = read_database(make_url("postgresql://reader:secret@localhost/test_db"),
                                         {"gallery_paths": self.paths, "samples": self.samples})
        setup = [call.args[0] for call in conn.exec_driver_sql.call_args_list]
        self.assertIn("READ ONLY", setup[0])
        self.assertTrue(all(statement.startswith("SET ") for statement in setup))
        select_sql = str(conn.execute.call_args_list[-1].args[0])
        self.assertNotIn("img_em", select_sql)
        self.assertNotIn("cap_em", select_sql)
        self.assertIn(".caption", select_sql)
        self.assertEqual(tables["VisDialCLIPCapDial"]["cohorts"]["targets"]["images_with_nonempty_caption"], 1)
        self.assertEqual(tables["VisDialSigLIPCapDial"]["status"], "table_absent_in_this_database")
        rows.close.assert_called_once()
        engine.dispose.assert_called_once()

    def test_failed_connection_does_not_expose_credentials_or_write_success_report(self):
        with tempfile.TemporaryDirectory() as folder:
            prefix = Path(folder) / "failed"
            output = io.StringIO()
            with patch("config.ConfigDB.SQLALCHEMY_DATABASE_URI", "postgresql://reader:private-password@localhost/old"), \
                    patch("scripts.audit_visdial_caption_coverage.load_track", return_value={}), \
                    patch("scripts.audit_visdial_caption_coverage.read_database", side_effect=RuntimeError("private-password")), \
                    contextlib.redirect_stdout(output):
                result = main(["--database", "test_db", "--output-prefix", str(prefix)])
            self.assertEqual(result, 1)
            self.assertNotIn("private-password", output.getvalue())
            self.assertFalse(json.loads(output.getvalue())["audit_completed"])
            self.assertFalse(prefix.with_suffix(".json").exists())


if __name__ == "__main__":
    unittest.main()
