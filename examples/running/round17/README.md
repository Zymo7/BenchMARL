# 第 17 轮第一阶段　预警触发的短时制动

复用第15轮 R00 各种子的 prefix.pt 和第16轮 E0、E2 的 best.pt。推理调用原始模型，不训练。第16.5轮校准表及场景生成函数为输入。输出位于 [第17轮实验目录](../../outputs/HAN研究/17_闭环减速干预)。

## 重现顺序

在仓库根目录的 Linux 环境中执行。原始仿真使用 CPU，主流程默认 26 个进程，可用 WORKERS 降低并发。补充时间诊断用 10 个进程。原始计算在主流程确定阈值后并行运行时间诊断，也可按如下顺序串行运行。

```bash
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/examples/running"
PY="$HOME/miniconda3/envs/benchmarl/bin/python"
Z=examples/outputs/HAN研究/17_闭环减速干预
sha256sum -c "$Z/protocol.sha256" "$Z/模型及校准.sha256"
"$PY" -m pytest -q tests/test_round17.py tests/test_round16_5.py tests/test_round16.py tests/test_round15.py tests/test_round14_collision.py tests/test_navigation_memory.py tests/test_avoidance.py
for stage in run delay analysis diagnose verify figures; do
  "$PY" -m "examples.running.round17.$stage"
done
```

已有同名原始分块会复用。完全重跑请用独立副本和空的 runs 目录。重新汇总会覆盖同名结果。仅复核归档可进入实验目录执行 `sha256sum --quiet -c 校验.sha256`。

## 文件说明

- run.py 先运行 42 个未制动批次。C0 在后台同时计算三种风险分数，用于匹配误报和划分预警时刻。随后 3 种预警 × 2 套阈值各运行 42 批。delay.py 单独运行 24 批。每批 256 个四智能体回合。动作采用 P3 确定性输出，当前指令经制动后交给原生 VMAS。曾经接触的团队继续仿真到全员抵达或 200 步，结局仍为碰撞。
- runs 中 npz 文件名依次为地图批、种子、场景、方法、阈值模式。场景 0/2 是空旷交叉/迁移，1/3 为静障，4/5 为动障，6/7 为同图中途反向。actions 每步每个体的最低三位依次表示开始一次制动、处于制动期、实际指令发生变化。threshold 为风险输出原始分数的阈值。C0 中 scores 的预测器轴依次对应 C1、C2、C3。只有 C0 缓存逐步分数。
- outcomes 以团队回合为单位，成功、碰撞、超时互斥。peer、fixed、moving 为整回合接触类型，可重叠。pre_changed_pct 统计首次接触前或导致首次接触的动作实际被改变的回合比例，无接触时计全程。avg_starts 与 avg_changed_steps 是每团队全程各个体合计的平均次数。成功耗时只在成功回合内计算。
- paired 和 intervals 的差值均为 arm 减 ref，以百分点表示。S/C/T 分别代表成功、碰撞、无碰撞超时。C_S 代表前者碰撞、后者成功。episodes 中 outcome 分别以 0/1/2 表示上述三种结局。first、alarm、action 从 1 计步，未发生记 −1。shadow_lead 为原始未制动轨迹上首撞动障个体的预警提前毫秒数，无有效警报或不适用为 −1。
- warnings 和 timing 使用同一 C0 轨迹上的首撞前五步划分。clean=1 排除任一对照在该五步窗口之前已经改变过动作的回合。first_action 按两条闭环轨迹上实际首次改指令的时刻分组，若先改变的是非涉事个体或早于五步窗口，另归一类。sources 包括全体回合，按未干预基线来源拆解碰撞差。contacts 按接触类型分别配对。
- latency 为探索性时序干预，diff 为立即制动减延迟制动。区间从固定阈值下的地图编号配对抽样 10,000 次，使用随机种子 170432。汇总没有重拟合校准阈值，也未对大量子组做多重比较校正。
