"""Validated standalone benchmark metadata/embeddings, independent of legacy DB tables."""

import json
from pathlib import Path

from Experiments.comparison_protocol import audit_metadata
from scripts.build_benchmark_embeddings import file_hash
from scripts.generate_benchmark_metadata import load_metadata


class FrozenGallery:
    def __init__(self, benchmark, metadata_path, index_root, device="cuda"):
        import numpy as np
        from Services.RetrievalEncoderService import RetrievalEncoderService

        self.paths = benchmark["gallery_paths"]
        records = load_metadata(metadata_path)
        audit_metadata(records, self.paths, benchmark["track"]["dataset"])
        indexed = {record["image_path"]: record for record in records}
        self.records = [indexed[path] for path in self.paths]
        root = Path(index_root)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest["schema"] != "rair_frozen_embeddings_v1" or manifest["gallery_paths"] != self.paths:
            raise ValueError("Embedding gallery differs from the frozen corpus/order")
        if manifest["gallery_records_sha256"] != benchmark["provenance"]["gallery_records_sha256"]:
            raise ValueError("Embedding corpus hash mismatch")
        if "image_inventory_sha256" in benchmark and manifest.get("image_inventory_sha256") != benchmark["image_inventory_sha256"]:
            raise ValueError("Embedding image bytes differ from the evaluation image inventory")
        if manifest["metadata_sha256"] != file_hash(metadata_path):
            raise ValueError("Embedding descriptions/facts differ from supplied metadata")
        if manifest["dtype"] != "float32" or manifest["normalization"] != "L2":
            raise ValueError("Unexpected embedding precision/normalization")
        self.manifest = manifest
        self.last_score_statistics = {}
        self.offsets = manifest["fact_offsets"]
        expected_offsets = [0]
        for record in self.records:
            expected_offsets.append(expected_offsets[-1] + len(record["visual_facts"]))
        if self.offsets != expected_offsets:
            raise ValueError("Offline fact embeddings do not match the indexed facts")
        self.matrices = {}
        for name in ("image", "description", "facts"):
            path = root / f"{name}.npy"
            if file_hash(path) != manifest["matrix_sha256"][name]:
                raise ValueError(f"Changed frozen {name} embedding matrix")
            matrix = np.load(path, mmap_mode="r", allow_pickle=False)
            count = self.offsets[-1] if name == "facts" else len(self.paths)
            if matrix.shape != (count, manifest["dimension"]) or matrix.dtype != np.float32:
                raise ValueError(f"Wrong {name} matrix shape or precision")
            for start in range(0, count, 2048):
                batch = matrix[start:start + 2048]
                if not np.isfinite(batch).all() or not np.allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-4):
                    raise ValueError(f"Invalid or non-normalized {name} matrix")
            self.matrices[name] = matrix
        self.encoder = RetrievalEncoderService(manifest["backend"], manifest["model"], manifest["revision"], device)
        self.fact_positions = {}
        for row, record in enumerate(self.records):
            for index, fact in enumerate(record["visual_facts"]):
                self.fact_positions.setdefault(fact, self.offsets[row] + index)

    def embed_texts(self, texts):
        import numpy as np

        if isinstance(texts, str):
            texts = [texts]
        output = np.empty((len(texts), self.manifest["dimension"]), dtype=np.float32)
        uncached = [(index, text) for index, text in enumerate(texts) if text not in self.fact_positions]
        for index, text in enumerate(texts):
            if text in self.fact_positions:
                output[index] = self.matrices["facts"][self.fact_positions[text]]
        if uncached:
            output[[index for index, _ in uncached]] = self.encoder.embed_texts([text for _, text in uncached])
        return output

    def rank(self, query, strategy="fusion", alpha=.9):
        import numpy as np

        if strategy not in {"image", "caption", "fusion"} or not 0 <= alpha <= 1:
            raise ValueError("Invalid retrieval policy")
        vector = self.embed_texts([query])[0]
        image = self.matrices["image"] @ vector if strategy != "caption" else None
        caption = self.matrices["description"] @ vector if strategy != "image" else None
        scores = image if strategy == "image" else caption if strategy == "caption" else alpha * image + (1 - alpha) * caption
        def statistics(values):
            if values is None:
                return None
            return {"min_p05_median_p95_max": np.percentile(values, [0, 5, 50, 95, 100]).tolist(),
                    "mean": float(np.mean(values)), "std": float(np.std(values))}
        self.last_score_statistics = {"calibration": "none_raw_cosine", "fusion_image_coefficient": alpha,
                                      "image": statistics(image), "description": statistics(caption)}
        order = np.argsort(-scores, kind="stable")
        return order, scores

    def evidence(self, order, scores, top_k):
        return [{"rank": rank, "caption": self.records[index]["description"],
                 "visual_facts": list(self.records[index]["visual_facts"]), "score": float(scores[index])}
                for rank, index in enumerate(order[:top_k], 1)]
