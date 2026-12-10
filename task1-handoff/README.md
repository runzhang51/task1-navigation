# 任务 1 · EB-Navigation 单图闭环

使用 EB 基础集的场景、原始指令、起点、朝向、相机俯仰和目标坐标。AI2-THOR 5.0.0 负责场景和动作，公共循环负责终止。C 策略用 SmolVLM-256M-Instruct 每轮读取一张当前 RGB，按原始字符串解析动作。[EB 环境源码](https://github.com/EmbodiedBench/EmbodiedBench/blob/9be4e980e9cd6bcb38373cd4aab7c32724bdd401/embodiedbench/envs/eb_navigation/EBNavEnv.py) · [AI2-THOR 5.0.0](https://github.com/allenai/ai2thor/releases/tag/5.0.0) · [模型版本](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/03ba0073fef899ac2cac7e7f8c15e6711b5ff32f)

[开发验收记录](measurements/development.md) · [开发集](tasks/development.json) · [正式集](tasks/formal.json) · [起点与到达验证](tasks/validation.json)

## 安装和单任务运行

克隆仓库或解压交接包后，在 Ubuntu 或带 WSLg 的 WSL2 中进入含 `install.sh` 的目录。CPU 配置使用 Python 3.10、`venv`、`curl` 和支持 GLX 的 X11 显示。Linux64 引擎约 807 MB，模型权重约 513 MB。首次安装后可以复用 `.runtime/eb-base.json`、`.runtime/smol` 目录和 `~/.ai2thor/releases/thor-Linux64-f0825767cd50d69f666c7f282e54abfe58f1e917`。`nav.prepare` 校验任务文件、官方引擎归档和模型权重的 SHA-256。若 PyPI 或官方资产域名受限，需要能访问上游或已有资产缓存。

```bash
bash install.sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m nav run --task eb-base-00 --strategy fixed --model none --out runs/team-fixed
.venv/bin/python -m nav run --task eb-base-09 --strategy examples/collision.py --model none --out runs/team-collision
.venv/bin/python -m nav run --task eb-base-00 --strategy c --model-path .runtime/smol --out runs/team-c
.venv/bin/python -m nav score runs/team-c
```

如直接访问模型站超时，可运行 `bash install.sh --hf-endpoint https://hf-mirror.com`。如已取得校验一致的官方引擎 ZIP，可给安装脚本加 `--thor-archive /path/to/archive.zip`。安装后默认读取 `.runtime/smol` 中的模型，`--model-path` 可指定缓存目录。运行目录每次使用一个新名称。启动、重置、每轮决策、模型请求和仿真动作各自记录耗时。若任务发生 `runtime_error`，命令保存日志和汇总，并以非零状态退出。

资源下载长时间停滞时会自动重试。网络中断后可重新运行同一安装命令，从已下载的 `.part` 文件续传。若 GitHub 或模型站无法访问，可从已有缓存复制 `.runtime/eb-base.json` 和 `.runtime/smol` 后重试安装。安装仍会校验 EB 数据和模型权重。

### 逐步看碰撞演示

用浏览器打开 [逐步回放](navigation-replay.html) 即可并排查看动作前后的画面、位移和朝向。页面默认暂停，支持切换上一步、下一步，也可按每步 3 秒播放。

```bash
.venv/bin/python -m nav run --task eb-base-09 --strategy examples/collision.py \
  --model none --step-delay 3 --out runs/slow-collision
.venv/bin/python -m nav replay runs/slow-collision/eb-base-09
```

`--step-delay 3` 让实时窗口在起始位姿和每轮结束时各停留 3 秒，并在终端输出每步动作和结果。`nav replay` 用保存的帧在该任务目录生成 `replay.html`。演示停留时间不计入逐轮耗时。

## 换成自己的策略

先复制 [策略模板](examples/strategy_template.py)，再用 `--strategy` 指向新文件。模板第一轮左转，第二轮停止，适合确认自定义文件已经加载。

```bash
cp examples/strategy_template.py my_strategy.py
.venv/bin/python -m nav run --tasks tasks/development.json --task eb-base-05 \
  --strategy ./my_strategy.py --model none --out runs/my-strategy
.venv/bin/python -m nav replay runs/my-strategy/eb-base-05
```

打开生成的 `runs/my-strategy/eb-base-05/replay.html`，就能看到 `LEFT → STOP` 两步。它会提前停止，因此 `summary.csv` 里的 `success` 为 `0`。本例用来验证策略接口。把自己的决策逻辑写进 `my_strategy.py`，重跑时给 `--out` 一个新的目录名。

每个策略文件导出一个可以无参构造的 `Strategy` 类。`reset()` 在每道题开始前调用，可以在里面清空记忆。`act(observation, history, model_client)` 每轮调用一次，返回下一步动作。

| 参数 | 策略能用到的信息 |
| --- | --- |
| `observation` | `instruction` 是任务指令，`rgb` 是当前相机图（PIL 图像），`feedback` 是上一轮结果，首轮为 `None`。上一轮受阻时，`observation.feedback.status` 为 `blocked`。 |
| `history` | 按时间排序的最近四轮。每条记录提供 `action` 和 `feedback.status`。 |
| `model_client` | 用 `generate(image, prompt)` 把图片和提示词发给模型，拿回原始回答。 |

策略要调用模型时，可参考 [C 的单图策略](nav/strategies/c.py)，并把命令中的 `--model none` 改为 `--model smolvlm`。下面两条命令用同一道找杯子的题更换策略。每条轨迹都会保存在各自的目录里。

```bash
.venv/bin/python -m nav run --tasks tasks/development.json --task eb-base-05 \
  --strategy c --model smolvlm --out runs/c-cup
.venv/bin/python -m nav run --tasks tasks/development.json --task eb-base-05 \
  --strategy ./my_strategy.py --model smolvlm --out runs/custom-cup
```

每一轮最终返回一个动作。解析接受 `FORWARD`、`LEFT`、`RIGHT`、`STOP`，允许首尾空白和一个结尾句点。`FORWARD` 标称 0.25 米，转向为 90°。非法返回占一轮并记录 `illegal`，仿真拒绝记为 `blocked`。策略一轮内可多次调用模型，每次实际请求都会记入调用预算和日志。

## 指标与回放

每回合记录 `initial.json`、`task.json`、`rounds.jsonl`、`result.json` 以及 `frames/`。每行包含前后 RGB 路径、前后位姿、请求列表、原始策略输出、解析动作、反馈和累计调用。`nav score` 从轨迹重算 `summary.csv` 和 `aggregate.json`。

- `STOP` 当步水平距离到 EB 目标坐标不超过 1 米即成功，超过 1 米计过早停止。
- 路径长度逐轮累加实际水平位移。非法输出和仿真拒绝分别统计，再相加得无效动作数。
- 每次实际模型请求计一次调用，包括规划、重试及抛出异常的请求。预算拒绝在请求发出前记录。
- 终止原因分为 `stop`、`step_budget`、`call_budget`、`runtime_error`。正式配置每任务 20 轮和 20 次模型调用。预算最后一次请求完成后仍可返回该轮动作。同轮发生主动停止优先计 `stop`，两个预算同时耗尽时记 `call_budget`。

```bash
.venv/bin/python -m nav.probe --task eb-base-00 --model-path .runtime/smol --out runs/team-views
.venv/bin/python -m tests.verify_thor --validation tasks/validation.json \
  --model-path .runtime/smol --out runs/team-metrics
```

## 正式集与交接

`python -m nav.curate --out runs/split-validation` 使用实际仿真动作核对原始起点和到达路径，记录排除项及验证证据。它从通过验证的 EB 基础场景挑选 8 个开发任务、24 个独立正式场景。开发标签覆盖初始前进受阻、初始看不见目标、目标可见但较远和正常到达，各两个。若原始起点缺少不可见案例，开发集从 EB 原始位姿将朝向转 180° 并重新验证可达。正式集按 EB 基础集的三个场景编号区间各取八项，使用原始位姿。

队友应在干净环境跑通固定策略，再只添加一个策略文件运行 `--strategy`。交回成功运行目录和所新增策略，核对 `rounds.jsonl`、帧及独立复算出的汇总。队友复现通过后，A、B、C 以相同任务清单、模型及预算运行。以下命令中，`team-fixed/manifest.json` 指该队友本人的成功运行清单。

```bash
.venv/bin/python -m nav run --tasks tasks/formal.json \
  --strategy c --model-path .runtime/smol \
  --teammate-reproduction runs/team-fixed/manifest.json --out runs/formal-c
```
