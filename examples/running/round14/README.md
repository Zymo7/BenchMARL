# 第 14 轮复评

第 14 轮已有模型的正式指标以 **子步碰撞复评** 为准。原始步末记录留在 `14_避障与避碰/eval`，用于同轨迹复现和配对比较。新的计分与汇总分别写到 `14_避障与避碰/子步碰撞复评/eval`、`tables` 和 `figures`。

在仓库根目录运行以下命令，使用已有的 benchmarl 环境、模型和地图。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/examples/running"
PY="$HOME/miniconda3/envs/benchmarl/bin/python"
"$PY" -m pytest -q tests/test_round14_collision.py tests/test_avoidance.py tests/test_universal_navigation.py tests/test_navigation_memory.py tests/test_censored_tanh.py
EVAL_WORKERS=10 "$PY" -u -m examples.running.round14.evaluate
"$PY" -m examples.running.round14.verify
"$PY" -m examples.running.round14.review_figures
```

- `evaluate` 仅读取现有权重。它跳过已有的子步评估文件，保存前会逐批核对原步末统计。若要另建独立结果集，可将 `evaluate.REVIEW` 指向新的输出目录。无需启动训练管理器。
- `collision.CollisionRecorder` 只在本轮原生 VMAS 的四智能体正式评估中观察物理状态。每个控制步依次检查动障位置更新后、每个物理子步结束后，以及到达者停驻位置恢复后。判据为任一对表面间隙 ≤ 0.005。计入终止步，屏蔽已结束团队，团队到达前仍计入先到达的实体。到达和仿真停止逻辑不变。观察器只在一次 `world.step()` 内包装 VMAS 的 `_integrate_state`，离开时恢复原方法。
- `review` 负责对照原始结果、核对权重与地图、汇总读出贡献和配对区间。若存在修正目录，`verify` 调用这一汇总并检查训练记录。若只需重新汇总已有的子步评估，可直接运行 `python -m examples.running.round14.review`。
- `analysis`、`lead`、`cases`、`sensitivity` 和 `figures` 沿用原始步末定义，供历史复现。原 `episode` 回放另有第 47、48 步的物理子步核查。它们不生成新的正式排名。
- 本次复评不修改训练奖励、三步风险、训练期间的验证曲线或模拟器动力学。若更改仿真器版本，先复查原生子步顺序、额外力的解释和与旧口径的一致性。

## 运动障碍时序对照

在上述整步移动的子步碰撞复评完成后运行以下命令。保留原始模型、地图、训练动力学和整步移动存档，结果单独写到 `14_避障与避碰/连续运动复评`。

```bash
EVAL_WORKERS=36 "$PY" -m examples.running.round14.evaluate --continuous
"$PY" -m examples.running.round14.motion_review
"$PY" -m examples.running.round14.motion_figures
```

`--continuous` 在正式复评中让脚本障碍沿同一正弦函数推进。每个控制步先保存起点，沿用原生 pre_step 计算终点和控制周期平均速度，在求力前恢复起点。VMAS 按每个子步起点求力，所有实体完成积分后将障碍放到相同子步终点。用同步位置计分，控制步末才更新观测。默认不带该选项仍可复现历史整步移动。不改变训练器和其他环境的默认时序。

`motion_review` 会检查所有权重和地图哈希、两种时序的全部静态回合、冻结支路等价性。表格中的 before/after 分别对应文件名所述比较的起点和终点，pp 为后者减前者的百分点。开关配对为关读到开读，HC1 干预为完整开读到干预。交互效应为连续移动下的开关差减整步下的开关差。test+confirm 仅合并两套同分布图，地图聚类区间按图集分层，三个训练种子保留在同一图内。
