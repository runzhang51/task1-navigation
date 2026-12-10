import base64
import json
from pathlib import Path

from .core import horizontal


ACTIONS = {"FORWARD": "前进", "LEFT": "左转", "RIGHT": "右转", "STOP": "停止"}
FEEDBACK = {
    "blocked": "动作受阻", "ok": "动作执行成功", "stopped": "主动停止",
    "illegal": "动作解析失败", "call_budget": "模型调用预算已用完", "error": "运行异常",
}


def write_replay(episode, out=None):
    episode = Path(episode).resolve()
    task = json.loads((episode / "task.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (episode / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError("episode has no decision rounds to replay")

    steps, images = [], {}
    for row in rows:
        for key in ("before_frame", "after_frame"):
            name = row[key]
            if name not in images:
                frame = (episode / name).resolve()
                if not frame.is_relative_to(episode / "frames") or frame.suffix.lower() != ".png":
                    raise ValueError(f"invalid replay frame path: {name}")
                images[name] = "data:image/png;base64," + base64.b64encode(frame.read_bytes()).decode("ascii")
        before, after = row["before_pose"], row["after_pose"]
        steps.append({
            "round": row["round"], "action": ACTIONS.get(row["action"], "未执行动作"),
            "status": FEEDBACK.get(row["feedback"], row["feedback"]), "feedback": row["feedback"],
            "before": row["before_frame"], "after": row["after_frame"],
            "distance": horizontal(before["position"], after["position"]),
            "yawBefore": before["yaw"], "yawAfter": after["yaw"],
            "detail": row.get("simulator_error") or row.get("error") or "",
        })

    data = json.dumps({"instruction": task["instruction"], "steps": steps, "images": images}, ensure_ascii=False)
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    destination = Path(out) if out else episode / "replay.html"
    destination.write_text(template.replace("__NAV_REPLAY_DATA__", data.replace("<", r"\u003c")), encoding="utf-8")
    return destination
