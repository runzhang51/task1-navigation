# 开发验收记录

环境为 Windows 上的 Ubuntu WSL2，使用 WSLg 的 Linux64 渲染和 SmolVLM-256M-Instruct 的 CPU 推理。第一次完整引擎下载、重组和校验用时 114.5 秒，解压用时 45.94 秒。模型权重下载用时 87.87 秒，模型文件下载命令总用时 101.00 秒。EB 任务从已有缓存读取。[下载记录](first-downloads.json)

| 检查 | 实测结果 | 证据 |
| --- | --- | --- |
| 单图闭环 | `FloorPlan11` 的反向视角输出 ` FORWARD.`，模型决策后执行前进 0.25 米并保存下一帧。仿真启动 8.18 秒，模型加载 1.74 秒，模型请求 18.87 秒，仿真步 0.33 秒。单轮试跑按预设步数预算结束。 | [轨迹](../runs/live-loop/eb-base-00-reverse-view/rounds.jsonl) · [动作前](../runs/live-loop/eb-base-00-reverse-view/frames/0000.png) · [动作后](../runs/live-loop/eb-base-00-reverse-view/frames/0001.png) |
| 双视角 | 同一个起点、同一条指令和同一个提示词。目标可见时输出 ` STOP.`，朝向转 180° 后目标不可见，输出改为 ` FORWARD.`。朝反方向前进后，目标的水平距离从 2.87 米增至 3.11 米。 | [请求结果和位姿](../runs/visual-response/probe.json) |
| C 单任务 | 原始起点第一轮主动停止，距目标 2.87 米。计一次模型调用和一次过早停止。 | [独立复算结果](../runs/c-development/summary.csv) |
| 固定策略回放 | `FloorPlan20` 的初始向前被拒绝，位移 0 米。左转 90° 后 RGB 变化，下一次前进 0.25 米。第 4 轮停止，策略队列中随后的 `RIGHT` 未执行。 | [轨迹及反馈](../examples/collision-replay/eb-base-09/rounds.jsonl) |
| 三条已知实轨迹 | 到达后停止记成功，包含 1 次非法输出、1 次碰撞、2 次真实模型请求。起点停止记过早停止。到达后用尽轮数记预算失败。六项自动化测试另覆盖调用预算、请求拒绝和路过后离开再停止。 | [分项复算结果](../runs/known-trajectories/summary.csv) · [自动化测试](../tests/test_scoring.py) |

初版严格按动作词解析时，观察到模型返回带句点的动作。最终的统一解析允许动作词后带一个句点，并保留原始返回。模型原始起点的过早停止和反向视角的错误前进都保留在上述回放里。
