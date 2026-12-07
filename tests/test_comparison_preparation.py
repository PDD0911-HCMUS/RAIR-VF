import io
import json
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from Experiments.comparison_protocol import (
    audit_metadata, construct_fixed_dialogues, fixed_feedback_context, metadata_jobs,
    summarize_fixed_rank_traces,
)
from scripts.download_visdial_corpus import COCO_BASE_URL, image_url, prepare_image
from scripts.prepare_comparison_data import audit_prior_results, digest, read_pinned_source, stage_flickr_tir, write_immutable
from scripts.prepare_flickr_tir_images import extract_gallery, obtain_archive


class ComparisonPreparationTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.paths = ["unlabeled2017/000000000001.jpg", "unlabeled2017/000000000002.jpg"]
        self.samples = [{"query_id": "val:1", "image_id": "1", "image_path": self.paths[0], "base_caption": "official caption"}]
        self.released = [{"img": self.paths[0], "dialog": ["official caption", *[f"QA canary {i}" for i in range(1, 11)]]}]

    def records(self):
        return construct_fixed_dialogues(self.released, self.samples, self.paths, "human")

    def metadata(self, path):
        return {"image_id": str(int(Path(path).stem)), "image_path": path, "description": "a visible scene",
                "visual_facts": ["a person"], "provenance": {"model_id": "example/model", "model_revision": "a" * 40,
                "prompt_sha256": "b" * 64, "generation_config_sha256": "c" * 64, "image_sha256": "d" * 64,
                "input_fields": ["image_pixels"]}}

    def jpeg_bytes(self):
        stream = io.BytesIO()
        Image.new("RGB", (2, 2), color="white").save(stream, format="JPEG")
        return stream.getvalue()

    def response(self, content):
        response = io.BytesIO(content)
        response.headers = {"Content-Length": str(len(content))}
        response.geturl = lambda: COCO_BASE_URL + self.paths[0]
        return response

    def test_dialogue_condition_keeps_official_caption_and_ten_rounds(self):
        record = self.records()[0]
        self.assertEqual(record["condition"], "human")
        self.assertEqual(record["initial_caption"], "official caption")
        self.assertEqual(len(record["feedback_turns"]), 10)

    def test_released_target_must_belong_to_exact_cohort(self):
        self.released[0]["img"] = self.paths[1]
        with self.assertRaises(ValueError):
            self.records()

    def test_released_caption_cannot_replace_official_initialization(self):
        self.released[0]["dialog"][0] = "more informative caption"
        with self.assertRaisesRegex(ValueError, "differs"):
            self.records()

    def test_missing_qa_is_not_padded_or_invented(self):
        self.released[0]["dialog"].pop()
        with self.assertRaisesRegex(ValueError, "exactly ten"):
            self.records()

    def test_future_qa_and_target_identity_are_not_in_visible_context(self):
        record = self.records()[0]
        for turn in range(11):
            context = fixed_feedback_context(record, turn)
            self.assertEqual(len(context["feedback_pairs"]), turn)
            self.assertNotIn("image_id", context)
            self.assertNotIn("image_path", context)
            self.assertNotIn("query_id", context)
            if turn < 10:
                self.assertNotIn(f'"QA canary {turn + 1}"', json.dumps(context))

    def test_invalid_turn_is_not_silently_clamped(self):
        for turn in [-1, 11, True, 0.5]:
            with self.subTest(turn=turn), self.assertRaises(ValueError):
                fixed_feedback_context(self.records()[0], turn)

    def test_metadata_jobs_cover_distractors_without_exposing_queries(self):
        jobs = list(metadata_jobs(self.paths, "visdial"))
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all(set(job) == {"image_id", "image_path"} for job in jobs))
        self.assertNotIn("official caption", json.dumps(jobs))
        self.assertNotIn("QA canary", json.dumps(jobs))

    def test_two_cumulative_origins_are_not_interchangeable(self):
        report = summarize_fixed_rank_traces(["a", "b"], {"a": [1, 50, 50], "b": [50, 50, 1]}, 50, max_turn=2)
        turn1 = report["turns"]["1"]
        self.assertEqual(turn1["cumulative_success@10_from_t0"], 0.5)
        self.assertEqual(turn1["cumulative_success@10_from_t1"], 0)
        self.assertEqual(turn1["pointwise_hit@10"], 0)
        self.assertIsNone(report["turns"]["0"]["cumulative_success@10_from_t1"])

    def test_pointwise_mrr_and_hits_are_not_replaced_by_best_so_far(self):
        report = summarize_fixed_rank_traces(["a"], {"a": [1, 50]}, 50, max_turn=1)
        self.assertEqual(report["turns"]["1"]["mrr"], 0.02)
        self.assertEqual(report["turns"]["1"]["pointwise_hit@10"], 0)
        self.assertEqual(report["turns"]["1"]["cumulative_success@10_from_t0"], 1)

    def test_partial_failure_keeps_valid_prior_ranks_and_fixed_denominator(self):
        report = summarize_fixed_rank_traces(["a", "b"], {"a": [2]}, 50, max_turn=1)
        self.assertEqual(report["cohort_size"], 2)
        self.assertEqual(report["incomplete_episodes"], 2)
        self.assertEqual(report["turns"]["0"]["mrr"], 0.25)
        self.assertEqual(report["turns"]["1"]["mrr"], 0)
        self.assertEqual(report["turns"]["1"]["cumulative_success@10_from_t0"], 0.5)

    def test_zero_based_or_out_of_gallery_ranks_fail(self):
        for rank in [0, -1, 51, True, float("inf"), "1"]:
            with self.subTest(rank=rank), self.assertRaises(ValueError):
                summarize_fixed_rank_traces(["a"], {"a": [rank]}, 50)

    def test_traces_cannot_silently_add_an_outcome_selected_cohort(self):
        with self.assertRaises(ValueError):
            summarize_fixed_rank_traces(["a"], {"favorable_extra": [1]}, 50)

    def test_uniform_metadata_schema_and_provenance_pass_but_not_semantic_certification(self):
        report = audit_metadata([self.metadata(p) for p in self.paths], self.paths, "visdial")
        self.assertEqual(report["covered_images"], 2)
        self.assertTrue(report["uniform_declared_policy"])
        self.assertFalse(report["semantic_grounding_verified"])
        self.assertFalse(report["image_hashes_matched_to_inventory"])

    def test_target_only_metadata_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            audit_metadata([self.metadata(self.paths[0])], self.paths, "visdial")

    def test_query_or_qa_metadata_field_is_rejected(self):
        records = [self.metadata(p) for p in self.paths]
        records[0]["official_query_caption"] = "leaked query"
        with self.assertRaises(ValueError):
            audit_metadata(records, self.paths, "visdial")

    def test_target_and_distractor_cannot_have_different_generation_policies(self):
        records = [self.metadata(p) for p in self.paths]
        records[0]["provenance"]["prompt_sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "uniform"):
            audit_metadata(records, self.paths, "visdial")

    def test_human_qa_generator_input_is_rejected(self):
        records = [self.metadata(p) for p in self.paths]
        records[0]["provenance"]["input_fields"] = ["image_pixels", "target_qa"]
        with self.assertRaises(ValueError):
            audit_metadata(records, self.paths, "visdial")

    def test_metadata_must_match_the_actual_image_inventory_when_supplied(self):
        records = [self.metadata(p) for p in self.paths]
        hashes = {path: "d" * 64 for path in self.paths}
        report = audit_metadata(records, self.paths, "visdial", image_hashes=hashes)
        self.assertTrue(report["image_hashes_matched_to_inventory"])
        hashes[self.paths[0]] = "e" * 64
        with self.assertRaisesRegex(ValueError, "different image bytes"):
            audit_metadata(records, self.paths, "visdial", image_hashes=hashes)

    def test_floating_model_revision_is_not_accepted(self):
        records = [self.metadata(p) for p in self.paths]
        records[0]["provenance"]["model_revision"] = "main"
        with self.assertRaises(ValueError):
            audit_metadata(records, self.paths, "visdial")

    def test_frozen_artifacts_are_not_overwritten(self):
        path = self.root / "artifact.json"
        write_immutable(path, b"original")
        write_immutable(path, b"original")
        with self.assertRaises(ValueError):
            write_immutable(path, b"different")
        self.assertEqual(path.read_bytes(), b"original")

    def test_fetch_requires_explicit_permission_flag_and_pinned_hash(self):
        path = self.root / "source.txt"
        with patch("scripts.prepare_comparison_data.urllib.request.urlopen") as network:
            with self.assertRaises(FileNotFoundError):
                read_pinned_source("https://example.org/source", path, digest(b"data"), False)
            network.assert_not_called()
        with patch("scripts.prepare_comparison_data.urllib.request.urlopen", return_value=self.response(b"changed")):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                read_pinned_source("https://example.org/source", path, digest(b"data"), True)
        self.assertFalse(path.exists())

    def test_cached_source_is_checked_without_network(self):
        path = self.root / "source.txt"
        path.write_bytes(b"data")
        with patch("scripts.prepare_comparison_data.urllib.request.urlopen") as network:
            self.assertEqual(read_pinned_source("https://example.org/source", path, digest(b"data"), False), b"data")
            network.assert_not_called()

    def test_image_download_url_is_https_and_path_restricted(self):
        self.assertTrue(COCO_BASE_URL.startswith("https://"))
        self.assertTrue(image_url(self.paths[0]).endswith(self.paths[0]))
        for path in ["../1.jpg", "/unlabeled2017/000000000001.jpg", "train2014/000000000001.jpg", "unlabeled2017/1.jpg"]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                image_url(path)

    def test_default_image_plan_never_downloads_or_creates_image_directories(self):
        root = self.root / "not-created"
        with patch("scripts.download_visdial_corpus.urllib.request.urlopen") as network:
            result = prepare_image(self.paths[0], root, False, False)
            network.assert_not_called()
        self.assertEqual(result["status"], "missing")
        self.assertFalse(root.exists())

    def test_download_publishes_only_a_decodable_jpeg(self):
        content = self.jpeg_bytes()
        with patch("scripts.download_visdial_corpus.urllib.request.urlopen", return_value=self.response(content)):
            result = prepare_image(self.paths[0], self.root, True, False)
        self.assertEqual(result["status"], "downloaded_verified")
        self.assertEqual(result["sha256"], digest(content))
        self.assertEqual((self.root / self.paths[0]).read_bytes(), content)
        self.assertEqual(list((self.root / "unlabeled2017").glob("*.part")), [])

    def test_corrupt_download_is_not_published(self):
        with patch("scripts.download_visdial_corpus.urllib.request.urlopen", return_value=self.response(b"bad image")):
            with self.assertRaises(OSError):
                prepare_image(self.paths[0], self.root, True, False)
        self.assertFalse((self.root / self.paths[0]).exists())
        self.assertEqual(list((self.root / "unlabeled2017").glob("*.part")), [])

    def test_corrupt_existing_file_is_not_silently_replaced(self):
        path = self.root / self.paths[0]
        path.parent.mkdir()
        path.write_bytes(b"existing invalid file")
        with patch("scripts.download_visdial_corpus.urllib.request.urlopen") as network:
            with self.assertRaises(OSError):
                prepare_image(self.paths[0], self.root, True, False)
            network.assert_not_called()
        self.assertEqual(path.read_bytes(), b"existing invalid file")

    def test_transient_network_error_retries_without_leaving_partial_files(self):
        with patch("scripts.download_visdial_corpus.urllib.request.urlopen",
                   side_effect=[urllib.error.URLError("temporary"), self.response(self.jpeg_bytes())]), \
                patch("scripts.download_visdial_corpus.time.sleep"):
            result = prepare_image(self.paths[0], self.root, True, False)
        self.assertEqual(result["status"], "downloaded_verified")
        self.assertEqual(list((self.root / "unlabeled2017").glob("*.part")), [])

    def test_native_flickr_stage_contains_only_requested_images_and_preserves_sources(self):
        source = self.root / "full_flickr"
        source.mkdir()
        content = self.jpeg_bytes()
        for name in ["1.jpg", "2.jpg", "3.jpg"]:
            (source / name).write_bytes(content)
        native = self.root / "native" / "Flickr30K"
        report = stage_flickr_tir(source, native, ["1.jpg", "2.jpg"], b"frozen CSV")
        self.assertEqual(report["images"], 2)
        self.assertEqual({p.name for p in (native / "images").iterdir()}, {"1.jpg", "2.jpg"})
        self.assertEqual({p.name for p in source.iterdir()}, {"1.jpg", "2.jpg", "3.jpg"})
        self.assertEqual((native / "test_1k_flickr.csv").read_bytes(), b"frozen CSV")
        self.assertFalse((native / "images" / "1.jpg").is_symlink())
        stage_flickr_tir(source, native, ["1.jpg", "2.jpg"], b"frozen CSV")

    def test_native_flickr_stage_refuses_extra_entries_instead_of_deleting_them(self):
        source = self.root / "full_flickr"
        source.mkdir()
        (source / "1.jpg").write_bytes(self.jpeg_bytes())
        native = self.root / "native"
        (native / "images").mkdir(parents=True)
        extra = native / "images" / "unexpected.txt"
        extra.write_text("keep this user file")
        with self.assertRaisesRegex(ValueError, "extra entries"):
            stage_flickr_tir(source, native, ["1.jpg"], b"CSV")
        self.assertEqual(extra.read_text(), "keep this user file")

    def test_download_refuses_https_to_http_downgrade(self):
        response = self.response(self.jpeg_bytes())
        response.geturl = lambda: "http://example.org/image.jpg"
        with patch("scripts.download_visdial_corpus.urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "insecure HTTP"):
                prepare_image(self.paths[0], self.root, True, False)
        self.assertFalse((self.root / self.paths[0]).exists())

    def archive_fixture(self, names):
        path = self.root / "release.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for name in names:
                archive.writestr(name, self.jpeg_bytes())
        return path

    def test_flickr_archive_checksum_is_checked_even_for_existing_cache(self):
        path = self.archive_fixture(["images/1.jpg"])
        spec = {"archive_bytes": path.stat().st_size, "archive_sha256": digest(path.read_bytes())}
        self.assertEqual(obtain_archive(spec, path, False), path)
        spec["archive_sha256"] = "0" * 64
        original = path.read_bytes()
        with self.assertRaises(ValueError):
            obtain_archive(spec, path, False)
        self.assertEqual(path.read_bytes(), original)

    def test_flickr_archive_download_is_not_implicit(self):
        with patch("scripts.prepare_flickr_tir_images.urllib.request.urlopen") as network:
            with self.assertRaises(FileNotFoundError):
                obtain_archive({}, self.root / "missing.zip", False)
            network.assert_not_called()

    def test_official_flickr_archive_extracts_only_the_manifest_images(self):
        path = self.archive_fixture(["images/1.jpg", "images/2.jpg", "images/3.jpg"])
        root = self.root / "Flickr30K"
        report = extract_gallery(path, root, ["1.jpg", "2.jpg"], b"official CSV")
        self.assertEqual(report["images"], 2)
        self.assertEqual({p.name for p in (root / "images").iterdir()}, {"1.jpg", "2.jpg"})
        self.assertEqual((root / "test_1k_flickr.csv").read_bytes(), b"official CSV")

    def test_flickr_archive_traversal_and_duplicate_names_are_rejected(self):
        for names in [["../1.jpg"], ["first/1.jpg", "second/1.jpg"]]:
            path = self.archive_fixture(names)
            with self.subTest(names=names), self.assertRaises(ValueError):
                extract_gallery(path, self.root / "native", ["1.jpg"], b"CSV")
        self.assertFalse((self.root / "native" / "images" / "1.jpg").exists())

    def test_flickr_archive_cannot_leave_unexpected_native_images_in_place(self):
        path = self.archive_fixture(["1.jpg"])
        root = self.root / "native"
        (root / "images").mkdir(parents=True)
        extra = root / "images" / "999.jpg"
        extra.write_bytes(self.jpeg_bytes())
        with self.assertRaises(ValueError):
            extract_gallery(path, root, ["1.jpg"], b"CSV")
        self.assertTrue(extra.exists())

    def test_history_audit_reports_overlap_without_selecting_favorable_outcomes(self):
        path = self.root / "e3_flickr_example.json"
        path.write_text(json.dumps({"config": {"dataset": "flickr30k"}, "results": [
            {"image_id": "0001", "methods": {"method": {"rank": 999}}},
            {"image_id": "2", "error": "failed", "methods": {}},
            {"image_id": "3", "methods": {"method": {"rank": 1}}},
        ]}))
        report = audit_prior_results([path], {"flickr30k": {"1", "2"}})
        result = report["datasets"]["flickr30k"]
        self.assertEqual(result["prior_attempted_target_overlap"], 2)
        self.assertEqual(result["prior_completed_target_overlap"], 1)
        self.assertEqual(result["overlapping_target_ids"], ["1", "2"])
        self.assertFalse(report["outcome_metrics_used_for_selection"])
        self.assertFalse(report["audit_exhaustive_over_all_past_experiments"])


if __name__ == "__main__":
    unittest.main()
