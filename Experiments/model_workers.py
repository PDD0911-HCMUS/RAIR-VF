"""Batch subprocess bridges keep native baseline dependencies separate from local LLMs."""

import json
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


class ModelWorker:
    def __init__(self, config, image_root=None, task="feedback"):
        self.config, self.image_root, self.task = config, image_root, task
        self.last_generation = {}

    def _run(self, requests):
        with tempfile.TemporaryDirectory(prefix="comparison-model-") as folder:
            folder = Path(folder)
            input_file, output_file, config_file = folder / "requests.json", folder / "responses.json", folder / "model.json"
            input_file.write_text(json.dumps(requests, ensure_ascii=True), encoding="utf-8")
            config_file.write_text(json.dumps(self.config, ensure_ascii=True), encoding="utf-8")
            command = [self.config["python"], str(ROOT / "Experiments/common_model_worker.py"),
                       "--task", self.task, "--requests", str(input_file), "--responses", str(output_file),
                       "--config", str(config_file)]
            if self.image_root is not None:
                command += ["--image-root", str(self.image_root)]
            subprocess.run(command, check=True, cwd=str(ROOT))
            result = json.loads(output_file.read_text(encoding="utf-8"))
        if set(result) != {request["episode_id"] for request in requests}:
            raise ValueError("Model worker response cohort mismatch")
        self.last_generation = result
        return result

    def respond_batch(self, requests):
        return self._run(requests)

    def ask_batch(self, requests):
        result = self._run(requests)
        if any("error" in value for value in result.values()):
            raise ValueError("Questioner failed after permitted retry")
        return {key: value["question"] for key, value in result.items()}
