# Task 1 导航实验交付

这个程序用 EB-Navigation 提供任务，用 AI2-THOR 执行动作，再用同一套规则给不同策略计分。仓库为小组交接使用，正式策略对比尚待运行。

- [新版项目交接文档](task1-handoff/HANDOFF.md) 包含安装和复跑命令、实验结果及后续工作。源码位于 `task1-handoff/`。
- [四步逐帧回放](navigation-replay.html) 下载后用浏览器打开，依次查看受阻、左转、前进和停止。
- [策略模板](strategy_template.py) 可以直接查看代码。交付包内也有这份模板。

## 先跑一次演示

在 Ubuntu 或带 WSLg 的 WSL2 中进入解压后含 `install.sh` 的目录。运行以下命令后，在浏览器打开 `runs/demo/eb-base-09/replay.html` 看每一步的前后帧。

```bash
bash install.sh
.venv/bin/python -m nav run --task eb-base-09 --strategy examples/collision.py \
  --model none --step-delay 3 --out runs/demo
.venv/bin/python -m nav replay runs/demo/eb-base-09
```

预期是前进受阻、左转 90°、前进 0.25 米、停止。初次安装会下载引擎和模型，若网络受限可参考交付包内 README 的缓存说明。

## 换成自己的策略

在同一目录复制模板，把决策逻辑写进 `my_strategy.py`。程序通过 `--strategy` 加载这个文件，其他参数继续使用同一道题。

```bash
cp examples/strategy_template.py my_strategy.py
.venv/bin/python -m nav run --tasks tasks/development.json --task eb-base-05 \
  --strategy ./my_strategy.py --model none --out runs/my-strategy
.venv/bin/python -m nav replay runs/my-strategy/eb-base-05
```

模板会先左转再停止，可在回放中确认共两步。复制后保留 `Strategy` 类和这两个方法。

- `reset()` 在每道题开始时调用，用来清空策略记忆。
- `act(observation, history, model_client)` 每轮调用一次，返回 `FORWARD`、`LEFT`、`RIGHT` 或 `STOP`。`observation.rgb` 是当前相机图，`observation.instruction` 是任务文字，`observation.feedback` 和 `history` 提供此前的动作反馈。

要让自定义策略询问模型，可参考包内 `nav/strategies/c.py` 中的 `model_client.generate(image, prompt)`，并把命令里的 `--model none` 改成 `--model smolvlm`。要跑现成的 C 策略，把 `--strategy ./my_strategy.py` 改成 `--strategy c`。每次重跑给 `--out` 一个新目录名。

`summary.csv` 给出分数，`rounds.jsonl` 保存逐步决策和反馈。到目标 1 米以内主动停下才计成功。请从干净环境跑通固定演示和模板，再把两个运行目录与新增策略文件交回，供小组核对复现。
