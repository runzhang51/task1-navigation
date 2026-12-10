import hashlib
import json
from pathlib import Path
from time import perf_counter

from .backends import ROOT


OBJECT_NAMES = {
    "bread": ("bread", "loaf of bread"),
    "cup": ("cup", "drinking cup", "mug", "coffee mug"),
    "kettle": ("kettle", "tea kettle", "electric kettle"),
    "pot": ("pot", "cooking pot", "saucepan", "metal cooking pot"),
    "toaster": ("toaster", "electric toaster", "bread toaster"),
}


class OwlViT:
    model_id = "google/owlvit-base-patch32"
    revision = "cbc355f"
    weights_sha256 = "4dbe0399f0b7d7c8dddf1535a98769cc30743bebc877aea681998c8d984ce52b"

    def __init__(self, device, model_path=None):
        import torch
        from transformers import OwlViTForObjectDetection, OwlViTProcessor

        started = perf_counter()
        self.torch = torch
        self.device = device
        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        path = Path(model_path or ROOT / ".runtime" / "owlvit")
        weights = path / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"OWL-ViT weights not found at {weights}")
        digest = hashlib.sha256()
        with weights.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != self.weights_sha256:
            raise ValueError("local OWL-ViT weights do not match the pinned model revision")
        self.processor = OwlViTProcessor.from_pretrained(path)
        self.model = OwlViTForObjectDetection.from_pretrained(path, use_safetensors=True).to(device).eval()
        self.load_seconds = perf_counter() - started

    def generate(self, image, prompt):
        from torchvision.ops import nms

        names = OBJECT_NAMES.get(prompt, (prompt,))
        inputs = self.processor(text=[[f"a photo of a {name}" for name in names]],
                                images=image, return_tensors="pt")
        with self.torch.inference_mode():
            outputs = self.model(**inputs.to(self.device))
        scores = outputs.logits[0].sigmoid().topk(min(2, len(names)), dim=-1).values.mean(dim=-1)
        centers = outputs.pred_boxes[0, :, :2]
        radius = outputs.pred_boxes[0, :, 2:] / 2
        corners = self.torch.cat((centers - radius, centers + radius), dim=-1).clamp(0, 1)
        boxes = corners * corners.new_tensor([*image.size, *image.size])
        keep = scores >= 0.015
        boxes, scores = boxes[keep], scores[keep]
        indices = nms(boxes, scores, 0.4)[:4]
        return json.dumps([
            {"score": round(float(scores[index]), 4),
             "box": [round(value, 2) for value in boxes[index].tolist()]}
            for index in indices
        ])
