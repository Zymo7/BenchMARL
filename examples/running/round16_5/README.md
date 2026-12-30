# 第 16.5 轮　等误报提前预警

从仓库根目录运行。依赖原 BenchMARL 环境和第 15 轮三个 R00 的 prefix.pt、第 16 轮 E0/E1/E2/E4 的三个 best.pt。所有计算在 CPU 上运行。模型只作推理。协议、图表和归档位于 [实验目录](../../outputs/HAN研究/16.5_等误报提前预警)。

```bash
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/examples/running"
PY="$HOME/miniconda3/envs/benchmarl/bin/python"
Q=examples/outputs/HAN研究/16.5_等误报提前预警
sha256sum -c "$Q/protocol.sha256"
"$PY" -m pytest -q tests/test_round16_5.py tests/test_round16.py tests/test_round15.py tests/test_round14_collision.py tests/test_navigation_memory.py tests/test_avoidance.py
"$PY" -m examples.running.round16_5.replay
"$PY" -m examples.running.round16_5.events
sha256sum -c "$Q/calibration.sha256"
for stage in analysis sensitivity mechanism verify figures; do
  "$PY" -m "examples.running.round16_5.$stage"
done
```

- replay 使用 15 个进程，可调低 WORKERS。已有 scores 分块会复用。重放需使用独立副本和空 scores 目录，重算表格和图会覆盖同名输出。只想检查原归档时进入实验目录执行 `sha256sum --quiet -c 校验.sha256`。
- 地图批次 165101、165102 只用于校准，165201 至 165204 只用于确认。场景 0/2 为空旷交叉/迁移，1/3 为静障，4/5 为常规动障，6/7 为同图反向。scores 中保存每个控制时刻五种方法的风险分数，列顺序 E0、E1、E2、E4、recent。只读取 length 内的活跃预测。who 为首次接触瞬间各个体接触同伴、大圆、小圆的布尔标记。静障图小圆不移动。
- 读取样本时核对地图和 P3 权重摘要。第 16 轮预测器复用相同的半精度缓存输入和全精度前向。recent 复用 E2 已有的 recent_only 模式，每步禁用旧矩阵并以上一步 E0 的预测构造误差。五个分支从同一冻结动作序列提取特征。
- events 冻结校准阈值并提取事件。大于阈值才报警。analysis 在独立阈值和同误报数两种条件下评估。每个种子独立定阈值。分组表 cross/swarm/peer/fixed 的阈值和安全分母沿用该动障大组。by_layout 另对每类布局分别匹配误报。每个 all 行中的原始计数为三种子合计，比例、时长和差值为种子等权平均。某种子没有正例时其比率及对应三种子平均记为 NaN。events.csv 的时间单位是毫秒，−1 表示漏报，agents_bitmask 用 1、2、4、8 表示四个体。step 从 1 开始，phase 为 0 至 6。
- sensitivity 补充逐帧负例和分布局统计。mechanism 拆分双方都报警的时刻变化与单方报警的差异，另给静障图对照。verify 直接遍历原始分数重建主指标。区间为 5,000 次配对地图重抽，随机种子 165381。等误报的每次重抽按带重复次数的负例分布重估 95% 分位，临界同分整组排除。冻结阈值的区间条件于既有校准集。
