"""Controlled adapters: actual upstream retrievers, not renamed RAIR substitutes."""

import ast
import asyncio
from collections import defaultdict
from contextlib import contextmanager
import inspect
import json
import logging
import os
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from Experiments.baseline_sources import verify_source
from Experiments.benchmark_protocol import canonical_hash
from scripts.build_benchmark_embeddings import file_hash


@contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class NativeRankExtension(ast.NodeTransformer):
    """Remove only ImageScope's output-list cap, without changing ranking scores."""
    def __init__(self):
        self.in_retrieval = False
        self.changes = 0

    def visit_FunctionDef(self, node):
        previous = self.in_retrieval
        self.in_retrieval = node.name == "stage1_retrieve"
        node = self.generic_visit(node)
        self.in_retrieval = previous
        return node

    def visit_Subscript(self, node):
        node = self.generic_visit(node)
        if self.in_retrieval and isinstance(node.slice, ast.Slice) and node.slice.lower is None \
                and isinstance(node.slice.upper, ast.Constant) and node.slice.upper.value == 15000:
            self.changes += 1
            return ast.copy_location(node.value, node)
        return node


class StableStage3Order(ast.NodeTransformer):
    """Preserve original candidate indices when several evaluations return Yes."""
    def __init__(self):
        self.in_evaluation = False
        self.changes = 0

    def visit_FunctionDef(self, node):
        previous = self.in_evaluation
        self.in_evaluation = node.name == "stage3_evaluate"
        node = self.generic_visit(node)
        self.in_evaluation = previous
        return node

    def visit_For(self, node):
        if self.in_evaluation and isinstance(node.target, ast.Name) and node.target.id == "correct_idx" \
                and isinstance(node.iter, ast.Name) and node.iter.id == "evaluated_correct_idx":
            self.changes += 1
            replacement = ast.parse("evaluated_sorted_names = [sorted_names[i] for i in evaluated_correct_idx]\n"
                                    "sorted_names = [name for i, name in enumerate(sorted_names) if i not in set(evaluated_correct_idx)]").body
            return [ast.copy_location(item, node) for item in replacement]
        return self.generic_visit(node)


def native_module(path, name, replacements=None, full_rank=False, fix_stage3=False):
    source = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    if replacements:
        counts = defaultdict(int)

        class Parameters(ast.NodeTransformer):
            def visit_Constant(self, node):
                if isinstance(node.value, str) and node.value in replacements:
                    counts[node.value] += 1
                    return ast.copy_location(ast.Constant(value=replacements[node.value]), node)
                return node
        tree = Parameters().visit(tree)
        if any(counts[key] != 1 for key in replacements):
            raise ValueError("Unexpected pinned ChatIR factory; parameterization must be reviewed")
    if full_rank:
        extension = NativeRankExtension()
        tree = extension.visit(tree)
        if extension.changes != 1:
            raise ValueError("Unexpected ImageScope rank-output cap; extension must be reviewed")
    if fix_stage3:
        extension = StableStage3Order()
        tree = extension.visit(tree)
        if extension.changes != 1:
            raise ValueError("Unexpected ImageScope stage-3 reorder loop; fix must be reviewed")
    module = ModuleType(name)
    module.__file__ = str(Path(path).resolve())
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), module.__dict__)
    return module


class RAIRAdapter:
    def __init__(self, config, benchmark, image_root, lane):
        from Experiments.frozen_gallery import FrozenGallery
        from Services.LocalLLMService import LocalLLMService
        from Services.VisDialGPTCLIPService import VisDialGPTCLIPService

        self.config = config
        self.gallery = FrozenGallery(benchmark, config["metadata"], config["index_root"], config.get("device", "cuda"))
        model = config["reasoning"]
        self.llm = LocalLLMService(model_name=model["model"], revision=model["revision"],
                                   device=config.get("device", "cuda"), dtype="bfloat16", local_files_only=True,
                                   context_window=model["context_window"])
        self.service = VisDialGPTCLIPService(vlm=self.gallery.manifest["model"], device=config.get("device", "cuda"),
                                           openai_service=self.llm, reasoning_model=model["model"])
        self.provenance = {"method": "RAIR-VF", "retrieval_variant": "exact_full_gallery_fusion_v2",
                           "paper_top200_pool_reproduction": False,
                           "description_source": "uniform_frozen_image_only_metadata",
                           "metadata_sha256": self.gallery.manifest["metadata_sha256"],
                           "embedding_model": self.gallery.manifest["model"],
                           "embedding_revision": self.gallery.manifest["revision"],
                           "llm": model, "discriminative_version": "log_idf_v2", "contradiction_version": "scoped_v2"}

    def rank_batch(self, requests):
        from Services.QVFSService import QVFS

        responses = []
        for request in requests:
            context = {"initial_query": request["initial_query"], "conversation": request["conversation"],
                       "feedback_pairs": [{"answer": text} for text in request["feedback"]],
                       "latest_user_message": request["latest_feedback"]}
            query, _ = asyncio.run(self.service.rewrite_query(context))
            rewrite = dict(self.llm.last_generation)
            start = time.perf_counter()
            order, scores = self.gallery.rank(query, self.config.get("strategy", "fusion"), self.config.get("fusion_alpha", .9))
            evidence = self.gallery.evidence(order, scores, self.config.get("evidence_top_k", 50))
            qvfs = QVFS(self.gallery, top_m=self.config.get("fact_top_m", 4))
            df = qvfs.fact_document_frequency(evidence)
            df_histogram = {str(value): sum(count == value for count in df.values()) for value in sorted(set(df.values()))}
            if self.config.get("use_qvfs", True):
                evidence = qvfs.select(query, evidence)
            selection_seconds = time.perf_counter() - start
            reasoning = asyncio.run(self.service.reasoning(None, query, evidence, context_state=context))
            responses.append({"episode_id": request["episode_id"], "ranking": [self.gallery.paths[index] for index in order],
                              "search_text": query, "system_message": json.dumps(reasoning, ensure_ascii=True),
                              "telemetry": {"rewrite": rewrite, "reasoning": dict(self.llm.last_generation),
                                            "retrieval_selection_seconds": selection_seconds,
                                            "candidate_count": len(evidence),
                                            "fact_count": sum(len(row["visual_facts"]) for row in evidence),
                                            "fact_df_histogram": df_histogram,
                                            "fraction_distinct_facts_df_gt_1": sum(value > 1 for value in df.values()) / len(df) if df else None,
                                            "raw_cosine_score_distributions": self.gallery.last_score_statistics,
                                            "encoder": dict(self.gallery.encoder.last_generation)}})
        return responses


def chatir_dialogue(request):
    if not request["conversation"]:
        return [request["initial_query"], *request["feedback"]]
    text = [request["initial_query"]]
    pending = ""
    for event in request["conversation"][1:]:
        if event["role"] == "assistant":
            pending = event["content"]
        else:
            text.append(f"{pending} {event['content']}".strip())
            pending = ""
    return text


class ChatIRAdapter:
    def __init__(self, config, benchmark, image_root, lane, questioner=None):
        import numpy as np
        import torch

        root, blip = Path(config["source_root"]).resolve(), Path(config["blip_root"]).resolve()
        source = verify_source("ChatIR", root)
        dependency = verify_source("BLIP", blip)
        checkpoint = Path(config["checkpoint"]).resolve()
        if file_hash(checkpoint) != config["checkpoint_sha256"]:
            raise ValueError("ChatIR checkpoint differs from the registered file hash")
        sys.path[:0] = [str(root), str(blip.parent), str(blip)]
        factory = native_module(root / "baselines.py", "rair_native_chatir", {
            "chatir_weights.ckpt": str(checkpoint), "BLIP/configs/med_config.json": str(blip / "configs/med_config.json"),
            "./BLIP": str(blip)})
        from transformers import BertTokenizer
        original_tokenizer = BertTokenizer.from_pretrained

        def pinned_tokenizer(name, *args, **kwargs):
            if name != "bert-base-uncased":
                raise ValueError("Unexpected native ChatIR tokenizer")
            return original_tokenizer(name, *args, revision=config["bert_tokenizer_revision"], local_files_only=True, **kwargs)

        with patch.object(BertTokenizer, "from_pretrained", side_effect=pinned_tokenizer):
            self.encoder, self.image_encoder = factory.BLIP_BASELINE()
        self.tokenizer = inspect.getclosurevars(self.encoder).nonlocals["model"].tokenizer
        self.paths = benchmark["gallery_paths"]
        self.questioner = questioner
        cache_key = canonical_hash({"corpus": benchmark["provenance"]["gallery_records_sha256"],
                                    "images": benchmark["image_inventory_sha256"], "checkpoint": config["checkpoint_sha256"],
                                    "source": source["source_tree_sha256_lf"], "dependency": dependency["source_tree_sha256_lf"]})
        cache = Path(config["cache_root"]) / cache_key
        cache.mkdir(parents=True, exist_ok=True)
        matrix_file, checksum_file = cache / "images.npy", cache / "images.sha256"
        if matrix_file.exists():
            if not checksum_file.is_file() or checksum_file.read_text().strip() != file_hash(matrix_file):
                raise ValueError("Unverified or changed ChatIR image cache")
            self.matrix = np.load(matrix_file, allow_pickle=False)
        else:
            batches = []
            batch_size = config.get("batch_size", 32)
            for start in range(0, len(self.paths), batch_size):
                tensors = torch.stack([self.image_encoder.processor(str(image_root / path)) for path in self.paths[start:start + batch_size]])
                with torch.no_grad():
                    features = self.image_encoder.model(tensors.to("cuda"))
                    features = torch.nn.functional.normalize(features.float(), dim=-1)
                batches.append(features.cpu().numpy())
                print(f"ChatIR corpus {min(start+batch_size,len(self.paths))}/{len(self.paths)}", flush=True)
            self.matrix = np.concatenate(batches)
            np.save(matrix_file, self.matrix, allow_pickle=False)
            checksum_file.write_text(file_hash(matrix_file) + "\n")
        if self.matrix.ndim != 2 or len(self.matrix) != len(self.paths) or not np.isfinite(self.matrix).all():
            raise ValueError("Invalid ChatIR image cache")
        self.batch_size = config.get("batch_size", 32)
        self.provenance = {"method": "ChatIR", "retriever": "native_dialogue_finetuned_BLIP",
                           "source": source, "BLIP_dependency": dependency, "checkpoint_sha256": config["checkpoint_sha256"],
                           "native_text_token_limit": 200, "native_separator": ", ",
                           "bert_tokenizer_revision": config["bert_tokenizer_revision"],
                           "fixed_feedback_replay": lane == "fixed", "answerer_replaced": lane == "adaptive",
                           "questioner_variant": "paper_few_shot_prompt_local_model" if questioner else "not_called",
                           "questioner_model": questioner.config if questioner else None}

    def rank_batch(self, requests):
        import numpy as np
        import torch

        responses = []
        for start in range(0, len(requests), self.batch_size):
            batch = requests[start:start + self.batch_size]
            texts = [", ".join(chatir_dialogue(request)) for request in batch]
            token_counts = [len(tokens) for tokens in self.tokenizer(texts, truncation=False)["input_ids"]]
            begin = time.perf_counter()
            with torch.no_grad():
                features = torch.nn.functional.normalize(self.encoder(texts).float(), dim=-1).cpu().numpy()
            scores = features @ self.matrix.T
            orders = np.argsort(-scores, axis=1, kind="stable")
            for index, request in enumerate(batch):
                responses.append({"episode_id": request["episode_id"], "ranking": [self.paths[row] for row in orders[index]],
                                  "search_text": texts[index], "system_message": "",
                                  "telemetry": {"input_tokens_before_native_truncation": token_counts[index],
                                                "native_text_token_limit": 200, "truncated": token_counts[index] > 200,
                                                "batch_amortized_seconds": (time.perf_counter()-begin)/len(batch)}})
        if self.questioner:
            questions = self.questioner.ask_batch(requests)
            for response in responses:
                response["system_message"] = questions[response["episode_id"]]
                response["telemetry"]["questioner"] = self.questioner.last_generation[response["episode_id"]]
        return responses


class ImageScopeAdapter:
    def __init__(self, config, benchmark, image_root, lane):
        root = Path(config["source_root"]).resolve()
        source = verify_source("ImageScope", root)
        sys.path.insert(0, str(root))
        os.environ["PYTHONPATH"] = str(root) + os.pathsep + os.environ.get("PYTHONPATH", "")
        order_policy = config.get("stage3_order", "stable_indices_v2")
        if order_policy not in {"stable_indices_v2", "upstream_v1"}:
            raise ValueError("Unknown ImageScope stage-3 order policy")
        native = native_module(root / "imagescope.py", "rair_native_imagescope", full_rank=True,
                               fix_stage3=order_policy == "stable_indices_v2")
        dataset = "VisDial" if benchmark["track"]["dataset"] == "visdial" else "Flickr30K"
        cache_key = canonical_hash({"corpus": benchmark["provenance"]["gallery_records_sha256"],
                                    "images": benchmark["image_inventory_sha256"], "source": source["source_tree_sha256_lf"],
                                    "models": config["models"]})
        self.work = (Path(config["cache_root"]) / cache_key).resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        engine = native.ImageScope.__new__(native.ImageScope)
        self.engine = engine
        model_paths = {key: str(Path(value["path"]).resolve()) for key, value in config["models"].items()}
        engine.args = SimpleNamespace(dataset=dataset, split="valid" if dataset == "VisDial" else "test", subset=False,
                                      tau=.15, top_k=20, alpha=3, stages=["s1", "s2", "s3"],
                                      restore_states=None, stage_skip_num=0, force=False, **model_paths)
        engine.top_k, engine.num_of_gpu = 20, 1
        engine.clip_version = "-".join(model_paths["clip_path"].split("/")[-1].split("-")[:4])
        engine.dir_name = str(self.work / "run")
        Path(engine.dir_name).mkdir(exist_ok=True)
        engine.logger = logging.getLogger("comparison.native_imagescope")
        engine.states = defaultdict(dict)
        engine.image_split = {Path(path).name: str((image_root / path).resolve()) for path in benchmark["gallery_paths"]}
        if len(engine.image_split) != len(benchmark["gallery_paths"]):
            raise ValueError("Native ImageScope filename identities are ambiguous")
        self.original_paths = {Path(path).name: path for path in benchmark["gallery_paths"]}
        engine.image_dict_split = {"all": engine.image_split}
        for attribute, filename in (
            ("stage1_reasoner_prompt", "prompt1_stage1_reasoner.txt"), ("stage2_reasoner_prompt", "prompt2_stage2_reasoner.txt"),
            ("caption_prompt", "caption.txt"), ("stage3_evaluator_prompt", "prompt3_stage3_evaluator.txt")):
            setattr(engine, attribute, (root / "prompts" / dataset / filename).read_text(encoding="utf-8"))
        engine.save_states = lambda *args, **kwargs: None
        engine.calculate_recall = lambda *args, **kwargs: {}
        with working_directory(self.work):
            engine.check_and_perpare_image_database()
        if set(engine.image_caption_dict) != set(engine.image_split):
            raise ValueError("ImageScope native image-only caption coverage is incomplete")
        self.previous_descriptions = {}
        self.provenance = {"method": "ImageScope", "source": source, "models": config["models"],
                           "stages": ["semantic_synthesis", "predicate_verification", "overall_evaluation"],
                           "tau": .15, "verification_candidates": 20, "evaluation_candidates": 3,
                           "description_source": "native_image_only_captioner_for_entire_corpus",
                           "extensions": ["caption_only_t0", "remove_rank_output_cap_15000", "disable_pickle_logging"],
                           "stage3_order": order_policy,
                           "adaptive_wrapper": lane == "adaptive", "true_targets_in_method_requests": False}

    def rank_batch(self, requests):
        engine = self.engine
        engine.states = defaultdict(dict)
        engine.task_data = []
        dummy_target = next(iter(engine.image_split))
        for index, request in enumerate(requests):
            previous = self.previous_descriptions.get(request["episode_id"], "A blank image.")
            engine.task_data.append({"instruction": request["latest_feedback"]})
            engine.states[index]["info"] = {"ref_img": None, "ref_img_path": None, "ref_img_desc": "A blank image.",
                                             "inst": request["latest_feedback"], "last_round_tgt_desc": previous,
                                             "tgt_img": dummy_target, "tgt_img_path": engine.image_split[dummy_target]}
        begin = time.perf_counter()
        with working_directory(self.work):
            engine.stage1_reason(multi_round=True)
            engine.stage1_retrieve()
            engine.stage2_verify()
            engine.stage2_rerank()
            engine.stage3_evaluate()
        responses, updates = [], {}
        for index, request in enumerate(requests):
            result = engine.states[index]["result"]
            ranking = [self.original_paths[name] for name in result["stage3_eval"]["sorted_names"]]
            if len(ranking) != len(self.original_paths) or len(set(ranking)) != len(ranking):
                raise ValueError("Native ImageScope returned a partial/invalid ranking")
            search_text = result["stage1_reason"]["json"]["step2"][0]
            updates[request["episode_id"]] = search_text
            counters = {stage: {key: value for key, value in data.items() if key in {"num_input_tokens", "num_output_tokens"}}
                        for stage, data in result.items() if isinstance(data, dict)}
            responses.append({"episode_id": request["episode_id"], "ranking": ranking, "search_text": search_text,
                              "system_message": "", "telemetry": {"native_stage_token_counters": counters,
                              "batch_amortized_seconds": (time.perf_counter()-begin)/len(requests)}})
        self.previous_descriptions.update(updates)
        return responses
