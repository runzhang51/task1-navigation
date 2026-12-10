import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
from pathlib import Path
from time import perf_counter

from PIL import Image

from .backends import BUILD, MODEL_ID, MODEL_REVISION, ROOT, SmolVLM, Thor
from .core import parse_action, pose, write_json
from .strategies.c import prompt_for
from .tasks import load_eb


def main():
    parser = argparse.ArgumentParser(description="Check SmolVLM on two actual views of one EB task")
    parser.add_argument("--task", required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    task = next(task for task in load_eb() if task["id"] == args.task)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "task.json", task)
    env = Thor(task["scene"])
    try:
        model = SmolVLM(args.device, args.model_path)
        rows = []
        prompt = prompt_for(task["instruction"])
        for index, delta in enumerate((0, 180)):
            variant = deepcopy(task)
            variant["start"]["yaw"] = (task["start"]["yaw"] + delta) % 360
            started = perf_counter()
            event = env.reset(variant)
            reset_seconds = perf_counter() - started
            rgb = Image.fromarray(event.frame).convert("RGB")
            image = f"view-{index}.png"
            rgb.save(args.out / image)
            target_ids = task["target"]["object_ids"]
            target_ids = {target_ids} if isinstance(target_ids, str) else set(target_ids)
            target_objects = [obj for obj in event.metadata["objects"] if obj["objectId"] in target_ids]
            started = perf_counter()
            raw = model.generate(rgb, prompt)
            rows.append({"frame": image, "pose": pose(event), "raw_output": raw,
                         "action": parse_action(raw), "target_id_matches": len(target_objects),
                         "target_visible": any(obj["visible"] for obj in target_objects),
                         "reset_seconds": reset_seconds, "inference_seconds": perf_counter() - started})
        write_json(args.out / "probe.json", {"prompt": prompt, "views": rows,
                   "changed_output": rows[0]["raw_output"].strip() != rows[1]["raw_output"].strip(),
                   "simulator_startup_seconds": env.startup_seconds, "model_load_seconds": model.load_seconds,
                   "simulator": {"package": importlib.metadata.version("ai2thor"), "build": BUILD,
                                 "platform": env.platform},
                   "model": {"id": MODEL_ID, "revision": MODEL_REVISION, "device": args.device,
                             "weights_sha256": model.weights_sha256,
                             "transformers": importlib.metadata.version("transformers"),
                             "torch": importlib.metadata.version("torch")},
                   "sources_sha256": {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in sorted((ROOT / "nav").rglob("*.py"))}})
    finally:
        env.close()


if __name__ == "__main__":
    main()
