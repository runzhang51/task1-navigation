import hashlib
import json

from .backends import ROOT


EB_REVISION = "9be4e980e9cd6bcb38373cd4aab7c32724bdd401"


def load_eb(path=ROOT / ".runtime/eb-base.json"):
    content = path.read_bytes()
    source_hash = hashlib.sha256(content).hexdigest()
    records = json.loads(content)["tasks"]
    return [_convert(record, index, source_hash) for index, record in enumerate(records)]


def _convert(record, index, source_hash):
    agent = record["agentPose"]
    return {
        "id": f"eb-base-{index:02d}", "scene": record["scene"], "instruction": record["instruction"],
        "start": {"position": agent["position"], "yaw": agent["rotation"], "horizon": agent["horizon"]},
        "target": {"object_ids": record["targetObjectIds"], "type": record["targetObjectType"],
                   "position": record["target_position"]},
        "arrival_m": 1.0,
        "source": {"revision": EB_REVISION, "split": "base", "index": index, "sha256": source_hash},
    }
