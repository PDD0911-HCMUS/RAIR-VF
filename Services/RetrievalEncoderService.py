"""Pinned CLIP/SigLIP encoder shared by new offline indices and online queries."""


class RetrievalEncoderService:
    def __init__(self, backend, model_name, revision, device="cuda", local_files_only=True):
        if backend not in {"clip", "siglip"}:
            raise ValueError("Expected clip or siglip")
        self.backend, self.model_name, self.revision = backend, model_name, revision
        self.device, self.local_files_only = device, local_files_only
        self.model = self.processor = None
        self.last_generation = {}

    def _load(self):
        if self.model is None:
            import torch
            from transformers import AutoModel, AutoProcessor

            self.processor = AutoProcessor.from_pretrained(self.model_name, revision=self.revision,
                                                          local_files_only=self.local_files_only)
            self.model = AutoModel.from_pretrained(self.model_name, revision=self.revision,
                                                  local_files_only=self.local_files_only,
                                                  torch_dtype=torch.float32).to(self.device).eval()

    @staticmethod
    def _pooled(output):
        import torch

        if torch.is_tensor(output):
            return output
        pooled = getattr(output, "pooler_output", None)
        if pooled is not None:
            return pooled
        raise TypeError("Expected pooled encoder features; unprojected token states are not a retrieval embedding")

    @classmethod
    def pooled_features(cls, model, inputs, modality, backend):
        if backend == "clip":
            if modality == "text":
                return model.text_projection(cls._pooled(model.text_model(**inputs)))
            return model.visual_projection(cls._pooled(model.vision_model(**inputs)))
        return cls._pooled(getattr(model, f"get_{modality}_features")(**inputs))

    def _encode(self, inputs, modality):
        import torch
        import torch.nn.functional as functional

        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            features = self.pooled_features(self.model, inputs, modality, self.backend)
            if features.ndim != 2 or not torch.isfinite(features).all() or (features.norm(dim=-1) == 0).any():
                raise ValueError("Invalid pooled retrieval features")
            return functional.normalize(features.float(), dim=-1).cpu().numpy()

    def embed_texts(self, texts):
        self._load()
        if isinstance(texts, str):
            texts = [texts]
        limit = self.model.config.text_config.max_position_embeddings
        raw = self.processor.tokenizer(list(texts), truncation=False)["input_ids"]
        self.last_generation = {"text_tokens_before_truncation": [len(tokens) for tokens in raw],
                                "text_encoder_limit": limit,
                                "truncated_texts": sum(len(tokens) > limit for tokens in raw)}
        inputs = self.processor(text=list(texts), padding="max_length", max_length=limit,
                                truncation=True, return_tensors="pt")
        return self._encode(inputs, "text")

    def embed_images(self, images):
        self._load()
        return self._encode(self.processor(images=images, return_tensors="pt"), "image")
