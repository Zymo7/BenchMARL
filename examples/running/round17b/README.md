# 第17轮第二阶段　相同预警下的制动与转向

在仓库根目录运行。使用本地 benchmarl 环境，仅 CPU 推理。需要第15轮的 P3 prefix、第16轮的 E0/E2 权重和第17轮第一阶段的阈值、C2 matched 原始分块及逐回合表。[输出目录](../../outputs/HAN研究/17B_减速与横向转向)包含原始记录和配对分析。

```bash
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/examples/running"
PY="$HOME/miniconda3/envs/benchmarl/bin/python"
W=examples/outputs/HAN研究/17B_减速与横向转向
sha256sum -c "$W/protocol.sha256" "$W/输入.sha256"
"$PY" -m pytest -q tests/test_round17b.py tests/test_round17.py tests/test_round16_5.py tests/test_round16.py tests/test_round15.py tests/test_round14_collision.py tests/test_navigation_memory.py tests/test_avoidance.py
for stage in run analysis audit figures controls contrast; do
  "$PY" -m "examples.running.round17b.$stage"
done
```

- run 默认使用 30 个进程，可调低 WORKERS。controls 是主比较完成交叉换位部分后的补充验证，共 10 个进程。已完成的同名分块会复用，完全重跑请使用独立副本和空 runs 目录。要核验现有归档，进入实验目录执行 `sha256sum --quiet -c 校验.sha256`。
- 旧地图复用 A0，其余各组完整重跑。172201、172202 两批为独立新图。场景编号 0/2 为空旷交叉/迁移，1/3 为静障，4/5 为动障，6/7 为突然反向。各臂首个报警的时刻和个体集合必须相同，之后随自身轨迹重新推理。这个约束只用于同一 E2 内的动作比较。补充预警器对照使用模型各自独立校准的冻结阈值，首报允许不同。
- A0 是纯制动，A1 是雷达选向，L/R 在全回合所有个体触发时固定选左或右。局部雷达 s 为归一化回波强度，n 为射线单位向量，e 为当前速度方向，p 为左法向。风险权重为 s⁴ × (0.25 + 0.75 max(0,n·e)) × (1 + clip((s−s_prev)/0.1,0,1))。若加权 n·p 之和为正则右转，反之左转。平局先按目标侧，仍平局则向左。转向侧在两步中保持不变，每步更新速度坐标系。
- 令 b 为原始制动指令相对 P3 指令的实际修正长度。用 b(−0.8e ± 0.6p) 修正 P3 指令，再按轴裁剪。首版把已裁剪的纵向修正向量直接与侧向叠加，在单轴饱和时不再正交，随机测试和仿真断言均捕获。保留 initial_assertion.log 供追溯，首版原始分块全部隔离。正文数据全部由修正实现重跑，没有使用首版结果。
- outcomes 编码 0/1/2 表示成功、碰撞、无碰撞超时。A2、best 仅在回合结束后选 L/R 或 L/R/A0 较好的结局，不可在线执行。pairs 表中行列为原 A0 与对应方法，S/C/T 表示成功/碰撞/超时。intervals 给出对应方法减去 A0 的差值，单位为百分点。重复抽取完整地图编号，保留其全部种子和布局，10,000 次，随机源 172333。
- timing 用 A0 团队首次实际动作修正至首次接触的时间分组，该动作可能来自队内其他个体。cases 复核第一阶段的失败子组，彼此可重叠。controls 和 control_ci 是补充预警器对照，A1 使用完整 E2，C1 使用 E0，C3 使用仅最近写入的 E2。各组都用相同雷达选向动作。
