# 训练免微调视觉导航项目交接

## 接手时已有的内容

原始交接包已包含 AI2-THOR 与 EB-Navigation 的接入、动作执行与相机取帧、计分程序、HTML 回放、固定动作演示，以及 8 道开发题和 24 道正式题。也已有 SmolVLM 的直接动作策略 `c` 和少量单题试跑。正式评测和三种提示策略的对比当时还没有完成。[原始 GitHub 交接版本](https://github.com/ZJUIer/task1-navigation/tree/9332227fbec766dc151b292415e9edd5e7e03a74)

本次接手后完成了本机环境安装和复现，新增了停止提示对照、OWL-ViT 视觉定位、深度导航、受阻重规划和统一目标状态，并保存了开发集与正式集的实跑结果。当前最高正式成绩是 **13/24（54.2%）**，由 `feedback_nav` 在 **20 步 / 20 次模型调用**的预算下取得。最新版 `target_state_nav` 在 **30 / 30** 时也达到 13/24。

## 新增的代码

| 文件 | 作用 |
|---|---|
| [examples/visual_stop.py](examples/visual_stop.py) | 保持 SmolVLM 和动作接口，明确提示“看见目标”和“已经靠近”是两个判断。用于停止提示的对照实验。 |
| [nav/grounding.py](nav/grounding.py) | 接入预训练 OWL-ViT，接收目标文字与 RGB 图像，返回带分数的检测框。模型权重固定版本并校验 SHA-256。 |
| [examples/grounded_nav.py](examples/grounded_nav.py) | 用检测框和深度估算目标位置，依据动作反馈更新相对位置，并在估计到达后主动停止。 |
| [examples/feedback_nav.py](examples/feedback_nav.py) | 保留多个目标候选，用深度图维护局部可通行地图。绕行时保持目标身份，受阻后重新规划。 |
| [examples/target_state_nav.py](examples/target_state_nav.py) | 用统一的 `TargetState` 管理检测框、三维位置、置信分数和来源帧，供规划、停止判断和日志共同使用。加入停止复核、重复视角检测，以及稳定前进时跳过部分模型调用的逻辑。 |
| [nav/backends.py](nav/backends.py)、[nav/core.py](nav/core.py)、[nav/__main__.py](nav/__main__.py) | 为新策略提供可选深度图、`--model owlvit`、策略诊断日志和运行配置记录。实验沿用原来的动作空间和计分规则。 |
| [nav/prepare.py](nav/prepare.py)、[watch_install.py](watch_install.py) | 增加 OWL-ViT 权重准备入口，以及原有模型和引擎的下载进度监控。 |
| [tests/test_target_state_nav.py](tests/test_target_state_nav.py) | 增加 3 项测试，覆盖新候选替换旧目标、仅靠历史位置不能停止、连续视角支持和置信衰减。共 9 项测试已通过。 |

策略只使用任务文字、相机观测、动作与执行反馈。模拟器里的目标坐标用于计分。实例分割标签仅在失败轨迹重放时用于诊断。

## 已完成的实验

单题成功要求在距真实目标水平距离 **1 米以内主动执行 `STOP`**。只进入 1 米范围但耗尽预算，仍然算失败。

### 8 道开发题

| 策略 | 步数 / 调用上限 | 成功 | 过早停止 | 受阻动作总数 | 模型调用总数 |
|---|---:|---:|---:|---:|---:|
| SmolVLM 直接动作 `c` | 20 / 20 | 0/8 | 8 | 0 | 9 |
| SmolVLM `visual_stop` | 20 / 20 | 0/8 | 8 | 0 | 8 |
| OWL-ViT `grounded_nav` | 20 / 20 | 5/8 | 0 | 17 | 107 |
| OWL-ViT `grounded_nav` | 30 / 30 | 6/8 | 0 | 22 | 121 |
| OWL-ViT `grounded_nav` | 45 / 45 | 6/8 | 0 | 30 | 136 |
| OWL-ViT `feedback_nav` | 30 / 30 | 8/8 | 0 | 3 | 125 |
| OWL-ViT `target_state_nav` | 30 / 30 | 8/8 | 0 | 3 | 100 |

- 单独修改停止提示未改善 SmolVLM 的过早停止。
- `grounded_nav` 从 20 步增加到 30 步后，水壶题 `eb-base-18` 在第 24 步成功。继续增加到 45 步，成功数仍是 6/8。
- 对两道一直失败的题回放后，确认烤面包机题 `eb-base-02-reverse-view` 曾出现正确检测但沿用了错误候选，锅题 `eb-base-03` 则识别到了目标，但绕障失败。引入目标候选管理和深度地图后，两题分别在第 13 和第 21 步成功，均无受阻动作。
- 统一目标状态版在 30 步开发集保持 8/8，模型调用由 125 次降到 100 次。

### 24 道正式题

| 策略 | 步数 / 调用上限 | 成功 | 过早停止 | 耗尽预算 | 受阻动作总数 | 平均路径 | 模型调用总数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `grounded_nav` | 20 / 20 | 11/24（45.8%） | 6 | 7 | 27 | 2.27 m | 293 |
| `feedback_nav` | 20 / 20 | **13/24（54.2%）** | 7 | 4 | 7 | 2.13 m | 285 |
| `target_state_nav` | 20 / 20 | 9/24（37.5%） | 4 | 11 | 13 | 2.30 m | 293 |
| `target_state_nav` | 30 / 30 | **13/24（54.2%）** | 5 | 6 | 16 | 2.72 m | 365 |

同为 20 步预算时，`feedback_nav` 相比 `grounded_nav` 多成功了两题，并将受阻动作从 27 次降到 7 次。`target_state_nav` 的停止复核减少了误停，但有 4 题到达 1 米内后仍未能确认停止。把其预算提高到 30 步后，烤面包机 `eb-base-07`、笔记本电脑 `eb-base-40`、书 `eb-base-45` 和脏衣篮 `eb-base-46` 分别在第 30、24、29、26 步成功。

### 30 步正式集仍失败的 11 题

| 现象 | 任务 | 诊断 |
|---|---|---|
| 对错误候选确认停止 | `06` 番茄、`13` 锅、`24` 枕头、`42` 盒子、`44` 马克杯 | 部分帧已经有正确检测框，但规划和停止仍沿用了错误候选。盒子题曾接近到 0.81 米。 |
| 到达附近后未通过停止复核 | `10`、`20`、`27` 垃圾桶 | 最近分别为 0.66、0.55、0.43 米。正确目标在近距离离开视野或检测不稳定，复核过程中继续转向或走远。 |
| 搜索耗尽预算 | `08` 生菜、`22` 笔记本电脑、`23` 台灯 | 生菜和笔记本多次可见，但检测框未对上。台灯早期有正确检测，后续反复转向并远离。 |

表中任务号省略了 `eb-base-` 前缀。以上结论来自对真实轨迹的重放和目标像素核对。

## 结果文件和交接位置

| 实验 | WSL 项目下的目录 |
|---|---|
| SmolVLM 直接动作 / 停止提示对照 | `runs/dev-c-20261209-213018`、`runs/dev-visual-stop-20261209-214701` |
| `grounded_nav` 开发集 20 / 30 / 45 步 | `runs/dev-grounded-final-20261210-090400`、`runs/dev-grounded-30-20261210-092438`、`runs/dev-grounded-45-20261210-093109` |
| `feedback_nav` 开发集 30 步 | `runs/dev-feedback-30-20261210-095333` |
| `target_state_nav` 开发集 30 步 | `runs/dev-target-state-30-20261210-112424` |
| `grounded_nav` 正式集 20 步 | `runs/formal-grounded-20261210-090947` |
| `feedback_nav` 正式集 20 步 | `runs/formal-feedback-20261210-100229` |
| `target_state_nav` 正式集 20 步 | `runs/formal-target-state-20261210-113311` |
| `target_state_nav` 正式集 30 步 | `runs/formal-target-state-30-20261210-114221` |

每个运行目录的 `summary.csv` 是逐题成绩，`aggregate.json` 是汇总，`manifest.json` 记录清单、模型权重和策略哈希。每题的 `rounds.jsonl` 记录动作、模型原始输出和反馈，`frames/` 保存相机图像。烤面包机与锅的修复回放已经保存在 `runs/dev-feedback-30-20261210-095333` 里对应任务的 `replay.html`。

## 复现步骤

在 Ubuntu 或带 WSLg 的 WSL2 中进入包含 `install.sh` 的源码目录。第一次安装建议把源码复制到 WSL 的 Linux 文件系统，之前在 `/mnt/d` 创建 Python 环境时文件写入明显较慢。

```bash
bash install.sh --hf-endpoint https://hf-mirror.com
.venv/bin/python -m nav.prepare --owlvit-only --hf-endpoint https://hf-mirror.com
.venv/bin/python -m unittest discover -s tests -v
```

先复现固定动作演示，准备正式批跑要求的复现清单。已有合格的组员复现清单时可以直接使用它。每次运行使用新的输出目录。

```bash
demo="runs/demo-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m nav run --task eb-base-09 \
  --strategy examples/collision.py --model none --out "$demo"
.venv/bin/python -m nav replay "$demo/eb-base-09"
```

复现目前最高分的 20 步正式配置：

```bash
out="runs/formal-feedback-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m nav run --tasks tasks/formal.json \
  --strategy ./examples/feedback_nav.py --model owlvit \
  --steps 20 --calls 20 --teammate-reproduction "$demo/manifest.json" \
  --out "$out"
```

复现新版的 30 步实验时，使用 WSL 中现成的 `tasks/formal-30.json`。如果交接副本里缺这个文件，可以从原清单生成一份，任务内容保持一致：

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("tasks/formal.json").read_text(encoding="utf-8"))
manifest["step_limit"] = manifest["call_limit"] = 30
with Path("tasks/formal-30.json").open("x", encoding="utf-8") as file:
    json.dump(manifest, file, ensure_ascii=False, indent=2)
    file.write("\n")
PY
```

```bash
out="runs/formal-target-state-30-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m nav run --tasks tasks/formal-30.json \
  --strategy ./examples/target_state_nav.py --model owlvit \
  --steps 30 --calls 30 --teammate-reproduction "$demo/manifest.json" \
  --out "$out"
.venv/bin/python -m nav score "$out"
```

## 后续需要完成的工作

1. **三种提示策略的公平对比。** 课程要求的直接动作提示、短程子目标提示、反馈重规划仍需在同一模型、同一观测、同一预算和同一批任务下各跑一次。现有 SmolVLM RGB 基线与 OWL-ViT 深度系统的差异同时涉及模型、观测和控制方法。现有阶段成绩应按系统版本报告。
2. **优先处理目标身份确认和近距离停止。** 给稳定但较弱的正确检测留出更换旧候选的机会。针对已经走近却丢失视野的情况，验证是否能用最近的可靠定位和相对位移完成停止，同时监测过早停止率。
3. **整理最终报告。** 汇总成功率、平均路径长度、无效动作、调用次数和过早停止率，配上可复现的运行配置和典型回放。当前正式集失败分析已经看过正式轨迹，后续调整应在开发集或新验证集上确认，并在报告里记录使用过的评测数据。
