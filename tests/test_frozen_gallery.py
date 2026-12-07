import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from Experiments.benchmark_protocol import canonical_hash
from Experiments.frozen_gallery import FrozenGallery
from scripts.build_benchmark_embeddings import file_hash
from scripts.generate_benchmark_metadata import metadata_record
from Services.RetrievalEncoderService import RetrievalEncoderService


class FrozenGalleryTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.paths = ["1.jpg", "2.jpg", "3.jpg"]
        records = []
        for index, path in enumerate(self.paths):
            (self.root/path).write_bytes(b"fixture image bytes")
            records.append(metadata_record(path, "flickr30k", self.root,
                           {"description": f"description {index}", "visual_facts": [f"fact {index}"]},
                           "test/model", "a"*40, {"do_sample": False}))
        self.metadata = self.root/"metadata.jsonl"
        self.metadata.write_text("\n".join(json.dumps(row) for row in records)+"\n")
        self.matrices = {"image": [[1, 0], [.8, .6], [0, 1]],
                         "description": [[0, 1], [.8, .6], [1, 0]],
                         "facts": [[1, 0], [1, 0], [0, 1]]}
        for name, values in self.matrices.items():
            np.save(self.root/f"{name}.npy", np.asarray(values, dtype=np.float32))
        self.manifest = {"schema": "rair_frozen_embeddings_v1", "gallery_paths": self.paths,
                         "gallery_records_sha256": canonical_hash(self.paths), "metadata_sha256": file_hash(self.metadata),
                         "dtype": "float32", "normalization": "L2", "dimension": 2, "fact_offsets": [0, 1, 2, 3],
                         "backend": "clip", "model": "test/model", "revision": "a"*40,
                         "matrix_sha256": {name: file_hash(self.root/f"{name}.npy") for name in self.matrices}}
        self.benchmark = {"track": {"dataset": "flickr30k"}, "gallery_paths": self.paths,
                          "provenance": {"gallery_records_sha256": canonical_hash(self.paths)}}
        self.encoder = Mock()
        self.encoder.embed_texts.return_value = np.asarray([[1., 0.]], dtype=np.float32)

    def load(self):
        (self.root/"manifest.json").write_text(json.dumps(self.manifest))
        with patch("Services.RetrievalEncoderService.RetrievalEncoderService", return_value=self.encoder):
            return FrozenGallery(self.benchmark, self.metadata, self.root, device="cpu")

    def test_offline_fact_vectors_are_reused_without_querying_the_encoder(self):
        gallery = self.load()
        np.testing.assert_allclose(gallery.embed_texts(["fact 0", "fact 2"]), [[1, 0], [0, 1]])
        self.encoder.embed_texts.assert_not_called()
        gallery.embed_texts(["new query"])
        self.encoder.embed_texts.assert_called_once_with(["new query"])

    def test_exact_fusion_and_raw_score_statistics(self):
        gallery = self.load()
        order, scores = gallery.rank("new query", "fusion", .9)
        self.assertEqual(order.tolist(), [0, 1, 2])
        np.testing.assert_allclose(scores, [.9, .8, .1])
        self.assertEqual(gallery.last_score_statistics["calibration"], "none_raw_cosine")
        self.assertEqual(len(gallery.evidence(order, scores, 50)), 3)
        self.assertEqual(gallery.rank("new query", "caption")[0].tolist(), [2, 1, 0])

    def test_hashes_order_offsets_and_normalization_fail_closed(self):
        original = dict(self.manifest)
        for change in ({"metadata_sha256": "changed"}, {"gallery_paths": list(reversed(self.paths))},
                       {"fact_offsets": [0, 1, 1, 3]}, {"normalization": "none"}):
            self.manifest = {**original, **change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load()
        self.manifest = original
        np.save(self.root/"facts.npy", np.asarray([[2, 0]]*3, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "Changed frozen"):
            self.load()
        self.manifest["matrix_sha256"]["facts"] = file_hash(self.root/"facts.npy")
        with self.assertRaisesRegex(ValueError, "non-normalized"):
            self.load()

    def test_projection_is_explicit_for_both_clip_modalities(self):
        import inspect
        import ast

        tree = ast.parse(inspect.getsource(RetrievalEncoderService))
        calls = [node.func.attr for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
        self.assertIn("text_projection", calls)
        self.assertIn("visual_projection", calls)
        self.assertNotIn("last_hidden_state", inspect.getsource(RetrievalEncoderService))

    def test_shared_feature_helper_projects_pooled_clip_outputs(self):
        from types import SimpleNamespace

        model = Mock()
        model.text_model.return_value = SimpleNamespace(pooler_output="pooled text")
        model.vision_model.return_value = SimpleNamespace(pooler_output="pooled image")
        with patch.object(RetrievalEncoderService, "_pooled", side_effect=lambda value: value.pooler_output):
            RetrievalEncoderService.pooled_features(model, {"input_ids": "tokens"}, "text", "clip")
            RetrievalEncoderService.pooled_features(model, {"pixel_values": "pixels"}, "image", "clip")
        model.text_projection.assert_called_once_with("pooled text")
        model.visual_projection.assert_called_once_with("pooled image")
        model.get_text_features.assert_not_called()

    def test_changed_image_inventory_cannot_reuse_old_vectors(self):
        self.benchmark["image_inventory_sha256"] = "new image bytes"
        with self.assertRaisesRegex(ValueError, "image bytes differ"):
            self.load()


if __name__ == "__main__":
    unittest.main()
