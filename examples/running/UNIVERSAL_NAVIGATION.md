# HAN 通用全向导航实验

从仓库根目录运行。训练和评估各使用新的输出目录。原始 Swarm4 和双通道环境保持原入口，新环境通过 `VmasTask.GENERAL_NAVIGATION` 的 `universal=True` 选择。研究记录见 [09 通用导航与在线适应](../outputs/HAN研究/09_通用导航与在线适应/README.md)。

## 复现实验

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=$HOME/miniconda3/envs/benchmarl/bin/python
R=examples/outputs/HAN研究/09_通用导航与在线适应/独立复跑
mkdir -p "$R"
"$PY" -m examples.running.navigation_sensor_sweep "$R/radar.csv"
"$PY" -m examples.running.audit_swarm_baselines "$R/旧模型复测"
for model in H0 adaptive; do
    for seed in 0 1 2; do
        "$PY" -m examples.running.train_universal_navigation "$model" --seed "$seed" --output "$R/train/$model-$seed" --frames 65536 --risk-cost .04 --perturb
        "$PY" -m examples.running.evaluate_universal_navigation "$R/train/$model-$seed" --output "$R/eval/$model-$seed" --per-layout 8 --events gain blackout
    done
done
"$PY" -m examples.running.evaluate_universal_navigation orca --output "$R/eval/orca" --per-layout 8
"$PY" -m examples.running.report_universal_navigation "$R"/eval/* --output "$R/summary.csv"
"$PY" -m examples.running.profile_navigation "$R/train/H0-0" "$R/train/adaptive-0" --output "$R/profile.csv"
```

初筛示例使用 65,536 步。正式单次训练默认 3,002,368 步。续训时指定同一配置和种子，向 `--resume` 传入可信的 `checkpoint_*.pt`，向 `--frames` 传入累计步数，输出到新目录。恢复策略、优化器、计数和安全乘子，环境重新采样，不保证复现不中断训练的轨迹。新检查点省略在策略训练的旧样本缓存。独立部署只需 `settings.json` 和 `actor.pt`。

## 接口和比较条件

- 每个体观测依次是二维速度、目标相对位置、上一条自身指令、从旧到新的单通道雷达。维数为 `6 + history × rays`。距离转为接近程度，近处值大，量程外为零。内部按静动态分开投射以便实现动态回波丢失，策略只能看到每个角度最近的可见回波。首帧重复填满历史。无通信、无场景编号输入，输出二维全向力，先到达的机器人停在目标处，仍可被撞。
- `--rays` 取 16、32、64 或 128，`--history` 取 1、3 或 5，`--encoder` 取 linear 或 cnn。环形卷积只处理雷达，步长为 1。mlp 选 linear 即纯全连接，选 cnn 即无记忆 CNN。H0 额外使用静态动作修正支路。gru、lstm 持续维护递归状态。Long 和 LSTP 适配版使用各自编码器。
- fixed、F1、F3、F6 和 adaptive 都使用静态动作支路及动态修正。adaptive 每四步写入一次，先读再写。两个门的输入包含当前特征、动态矩阵各行范数和实际速度相对标称自由运动的误差。VMAS 的标称预测为 `0.75 v(t-1) + 0.1 u(t-1)`。该先验取自当前仿真的阻尼、质量和步长。碰撞也能引发误差，不能将门的变化直接解释成系统辨识。保留率范围为 0.8 至 1，写入倍率为 0 至 2，初值分别为 0.9 和 1。门和静态参数由 PPO 学习，部署时每个体只更新本地状态。
- 默认 IPPO、S5、G1 首次碰撞成本。每批 4,096 步，128 个环境，4 轮，每小批 512 步。可用 `--algorithm mappo` 切换到汇集各个体观测的集中价值网络。`--agents 8 --mix-counts` 每回合随机启用 4 或 8 个体，未启用槽位移至场外并在损失中排除。
- `--risk-cost .04` 在训练时根据真实相对运动线性外推一秒内的最近表面距离，接近时按风险扣分。`--budget .05` 按已结束回合的碰撞率动态调整首次团队碰撞成本，步长 0.5、乘子范围 0 至 10，不能保证碰撞率达标。`--hard-fraction .4` 在重置时额外抽样运动障碍、窄口和遮挡布局，不回放旧策略动作。
- 参考 [Long 等](https://arxiv.org/pdf/1709.10082) 和 [LSTP-Nav v5](https://arxiv.org/pdf/2408.16370#page=4) 的策略结构。long 使用两层卷积和全连接融合，默认 3 帧。lstp 使用双层 GRU、四头时间注意力、运动特征残差和动作头，默认 5 帧。两者适配 360° 雷达、上步指令、全向控制和 BenchMARL 的高斯动作头。未复现原仿真器、差速控制或配套训练流程。[ORCA](https://gamma-web.iacs.umd.edu/ORCA/) 适配版使用邻近对象精确状态和圆盘半平面约束，以标称力跟踪目标速度。约束冲突时优先保留较近约束，遇到不可行约束跳过。该参考有额外信息，难以直接比较抗雷达中断效果。

## 三步动作风险奖励

在训练命令中加入 `--three-step-cost 0.02`。例如，使用 `--rays 32 --encoder cnn --history 3` 比较三帧输入，使用 `--history 1` 比较单帧输入。省略 `--perturb` 即保持常规任务，省略 `--three-step-cost` 即关闭这一项。独立的一秒外推项 `--risk-cost` 默认为零，两项同时启用会累加。

每次物理更新前，按本机当前实际指令保持 3 步来预测自由运动，采用 VMAS 的单位质量、每步 0.25 阻尼、0.1 秒步长和 5 个子步。其他智能体与运动障碍按最近速度匀速外推。只用已经发生的位移估计障碍速度，首步按零处理。取三个未来步末与所有有效对象的最小表面间隙 d，扣除 `three_step_cost × clamp(1 − d / 0.03, 0, 1)`。只向尚未到达的有效智能体计费，排除自身。训练奖励读取环境状态，部署观测、HAN 门控和写入频率保持原样。

## 独立评估

地图种子由 `--split validation/test/unseen` 分别固定。unseen 改变静障布局和窄口宽度。每种布局使用相同回合数，保持种子、每布局样本数、时限和地图哈希一致。规模测试支持 4、8、16、32，`--fixed-density` 按数量同比扩大面积，静障和运动障碍数量不同比扩展。编队使用 `--swarm` 单列。

```bash
"$PY" -m examples.running.evaluate_universal_navigation "$R/train/adaptive-0" --output "$R/events" --events gain wind drag delay reverse stop speed blackout --modes freeze clear retention write
"$PY" -m examples.running.evaluate_universal_navigation "$R/train/adaptive-0" --output "$R/16" --agents 16 --fixed-density --split unseen
"$PY" -m examples.running.evaluate_universal_navigation "$R/train/adaptive-0" --output "$R/swarm" --swarm
```

默认第 24 步发生扰动。gain 将执行增益降至 0.6，wind 加入模长 0.28 的恒定外力，drag 加入与速度反向的阻力，delay 延时两步。reverse、stop、speed 分别使运动障碍反向、停止和提速，仅在有运动障碍的布局解释这些结果。blackout 使雷达全部失效 12 步。常规组仍包含原生的动态回波遮挡布局。`--perturb` 在训练时混入以上事件，发生时间在第 12 至 40 步之间。已训练的事件类型不能称为未见扰动。

干预与普通控制使用同一场景。freeze 从扰动开始冻结动态矩阵，clear 只在该步清空矩阵，活动累积量继续保留。retention 将保留率固定为 0.9，write 将写入倍率固定为 1。固定门包含改变平均强度的影响。每次保存逐回合张量和分布局汇总。恢复指标比较与普通无干预轨迹的五步目标距离进展，首窗落后超过 0.01 计入受影响样本，首次落后不超过 0.01 且自身进展超过 0.01 的窗口末端算恢复。单列未恢复数量。该指标衡量通行进度，安全性另看碰撞和成功。

## 分阶段批处理

```bash
"$PY" -m examples.running.universal_study perception "$R/stages" --match 3000
"$PY" -m examples.running.universal_study adaptation "$R/stages" --kinds adaptive H0 gru --seeds 5
```

命令默认输出作业清单，加 `--execute` 后逐项执行。perception 比较束数、编码器和帧数，safety 分离风险、预算、困难布局和 MAPPO，adaptation 比较是否混入扰动及各项记忆干预，scale 比较固定面积和固定密度，capacity 扫描网络宽度，references 对齐参考方法的历史帧和束数。默认三个训练种子，重要结论至少五个。只复用命令完全一致且已完成的作业。训练时若个别批次没有回合结束，日志的回合均值为 NaN，数值稳定性请核查 updates.csv。

结果聚合只接收相同评估协议，置信区间由训练种子均值重采样 10,000 次得到，单个种子留空。使用 `--reference gru:参数个数` 选定普通条件下的唯一参照，要求每个种子都有安全完成回合。同训练和输入条件下，安全成功率最多低 2 个百分点、碰撞率最多高 1 个百分点、成功用时最多高 5%，再取各模型实测参数最小值。请先确认参照本身达标。汇总记录是观测到的最小规模，不能外推为理论下限。
