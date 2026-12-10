import hashlib
import os
from pathlib import Path
from time import perf_counter


BUILD = "f0825767cd50d69f666c7f282e54abfe58f1e917"
MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
MODEL_REVISION = "03ba0073fef899ac2cac7e7f8c15e6711b5ff32f"
MODEL_SHA256 = "74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e"
ROOT = Path(__file__).resolve().parents[1]


class Thor:
    def __init__(self, first_scene, *, render_depth=False):
        from ai2thor.controller import Controller
        from ai2thor.platform import CloudRendering, Linux64

        platform = os.environ.get("NAV_THOR_PLATFORM", "Linux64")
        executable = os.environ.get("NAV_THOR_EXECUTABLE")
        started = perf_counter()
        self.controller = Controller(
            platform={"CloudRendering": CloudRendering, "Linux64": Linux64}[platform],
            local_executable_path=executable,
            commit_id=BUILD,
            scene=first_scene,
            width=300,
            height=300,
            gridSize=0.25,
            snapToGrid=False,
            visibilityDistance=10,
            fieldOfView=100,
            renderDepthImage=render_depth,
            server_start_timeout=45,
            server_timeout=20,
        )
        self.startup_seconds = perf_counter() - started
        self.platform = platform
        self.render_depth = render_depth

    def reset(self, task):
        event = self.controller.reset(task["scene"])
        if not event.metadata["lastActionSuccess"]:
            raise RuntimeError(event.metadata["errorMessage"])
        pose = task["start"]
        return self.controller.step(
            action="Teleport", position=pose["position"],
            rotation={"x": 0, "y": pose["yaw"], "z": 0},
            horizon=pose["horizon"], standing=True, raise_for_failure=True,
        )

    def step(self, action):
        return self.controller.step(**{
            "FORWARD": {"action": "MoveAhead", "moveMagnitude": 0.25},
            "LEFT": {"action": "RotateLeft", "degrees": 90},
            "RIGHT": {"action": "RotateRight", "degrees": 90},
        }[action])

    def close(self):
        self.controller.stop()


class SmolVLM:
    def __init__(self, device, model_path=None):
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor

        started = perf_counter()
        self.torch = torch
        self.device = device
        self.dtype = torch.float32 if device == "cpu" else torch.float16
        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        cached_model = ROOT / ".runtime" / "smol"
        if model_path is None and (cached_model / "model.safetensors").is_file():
            model_path = cached_model
        source = model_path or MODEL_ID
        options = {} if model_path else {"revision": MODEL_REVISION}
        self.weights_sha256 = MODEL_SHA256
        if model_path:
            with (Path(model_path) / "model.safetensors").open("rb") as weights:
                digest = hashlib.sha256()
                for chunk in iter(lambda: weights.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != MODEL_SHA256:
                raise ValueError("local SmolVLM weights do not match the pinned model revision")
        self.processor = AutoProcessor.from_pretrained(source, **options)
        self.model = AutoModelForVision2Seq.from_pretrained(
            source, torch_dtype=self.dtype, **options,
        ).to(device).eval()
        self.load_seconds = perf_counter() - started

    def generate(self, image, prompt):
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt},
        ]}]
        text = self.processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=text, images=[image], return_tensors="pt")
        inputs = inputs.to(self.device, dtype=self.dtype)
        with self.torch.inference_mode():
            tokens = self.model.generate(**inputs, max_new_tokens=16, do_sample=False)
        return self.processor.decode(
            tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
