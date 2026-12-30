# 第 16 轮　预测误差与环境记忆

这一轮用同一批闭环 P3 轨迹训练预测器。预测器逐步更新自身状态，全程没有接管动作。主要问题是动障接近时，预测误差驱动的赫布记忆能否改善未来 0.3 秒的最小间隙预测。评测协议、原始轨迹、检查点和汇总表保存在 [实验目录](../../outputs/HAN研究/16_预测误差与环境记忆)。

## 重现

在仓库根目录运行。需要第 15 轮 runs/R00-{0,1,2}/prefix.pt，Linux 上的 benchmarl 环境和 Noto Sans CJK 字体。采集、训练与测试均可使用 CPU。采集默认 18 个工作进程，训练同时处理 3 个种子，每个种子完成 E0 后并行训练 4 条附加支路。可分别调低 WORKERS 和 SEED_WORKERS。

```bash
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/examples/running"
PY="$HOME/miniconda3/envs/benchmarl/bin/python"
R=examples/outputs/HAN研究/16_预测误差与环境记忆
sha256sum -c "$R/protocol.sha256"
"$PY" -m pytest -q tests/test_round16.py tests/test_round15.py tests/test_round14_collision.py tests/test_navigation_memory.py tests/test_avoidance.py
"$PY" -m examples.running.round16.collect
"$PY" -m examples.running.round16.train
"$PY" -m examples.running.round16.score
"$PY" -m examples.running.round16.diagnose
"$PY" -m examples.running.round16.analysis
"$PY" -m examples.running.round16.history
"$PY" -m examples.running.round16.figures
```

- 已有的轨迹分块、带 done.json 的完整训练会被复用。读取时核对轨迹的地图和 P3 检查点摘要。需要完全重训时请使用独立副本及空的 trajectories 和 runs 目录。重算会更新对应汇总文件，复核已归档文件可直接进入实验目录执行 `sha256sum --quiet -c 校验.sha256`。
- collect 以原生 VMAS 的 5 个子步采集动作和标签。每列对应一个回合中的一个体。data 在首次团队碰撞前建立有效窗口，间隙纳入即将导致碰撞的动作，雷达目标要求回波采样早于首次接触。模型只读取局部特征。32 步分段保留状态，切断跨段梯度。
- score 在独立验证集核对最佳轮次并确定预警阈值。测试时关闭 E2 读出或从起点禁写都应精确复现 E0。E2shuffle 把每一步写入的误差循环错移 3 个扇区，保留原门控输入。它是方向诊断，无单独训练。
- analysis 中 moving 是主分组，moving_near 覆盖动障图中接近任何物体的样本。全部主统计按种子内窗口平均再对三个种子等权。paired 中误差比较为 100 × (1 − 后者 / 前者)，风险指标为后者减前者的百分点。重抽单位为跨布局和种子共享的地图编号。若无正例，召回率留作 NaN。decision.json 只用预设的五项判据。
- diagnose 用实际未来间隙拆解预测修正。history 是补充诊断，固定已训练好的 E2，去掉历史矩阵并用 E0 的上一步预测计算本步误差。仅保留最近一次写入，仍有原有感知历史。两项诊断均不用于选模、定阈值或判定过关。
