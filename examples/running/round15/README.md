# 第 15 轮静态训练和动障泛化

使用第 14 轮 IPPO 训练器，共享优化配置、奖励 R00 和 128 × 32 采样。运行目录为仓库根目录。依赖 benchmarl 环境和支持 CUDA Graph 的 GPU。训练命令应在新的输出目录执行，已有训练日志会触发防覆盖检查。已有结果可直接执行最后三行重新汇总。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/examples/running"
PY="$HOME/miniconda3/envs/benchmarl/bin/python"
"$PY" -m pytest -q tests/test_round15.py tests/test_round14_collision.py tests/test_avoidance.py tests/test_navigation_memory.py tests/test_universal_navigation.py tests/test_censored_tanh.py
"$PY" -m examples.running.round15.maps
for seed in 0 1 2; do
  for group in R00 Lag3 Lag3D4; do
    "$PY" -m examples.running.round15.train "$group" "$seed" || exit 1
  done
done
"$PY" -m examples.running.round15.evaluate
"$PY" -m examples.running.round15.verify
"$PY" -m examples.running.round15.summary
"$PY" -m examples.running.round15.figures
"$PY" -m examples.running.round15.report
```

- maps.py 使用独立随机源构造训练、验证和测试图。训练地图库每个种子 65,536 张，四类各 16,384 张，打乱后按需取用。验证只含四类静态图。测试图按编号配对，不向模型提供布局、运动参数或障碍真值。
- train.py 沿用第 14 轮 Job，以子类指定地图、静态环境、验证分组和策略。每次先训练 P3 到第 512 批并保存优化器、环境等状态。P3 继续训练至第 733 批。两个分支分别从第 512 批出发，冻结 P3，在相同预算下训练 221 批。每个种子共执行 955 批。只使用第 733 批权重比较。
- window.py 保留 Lag3 的滞后三步关联和逐步读出。每四步平均 ABC 活动，加入独立的 16 × 8 可学习 D，再进行 tanh 有界写入。窗口写入率为四步逐通道平均门值乘以 1 + ρ + ρ² + ρ³，截到 1，ρ 为 2 的负四分之一次方。每次提交旧矩阵乘 0.5，维持时间半衰期。该缩放只匹配恒定输入下的线性写入量。D 在活动中独立于前后神经元，仍受整次写入门控制。初值为零，跨回合清除窗口和快权重。
- evaluate.py 仅做确定性推理。prefix 是两个冻结 HAN 关掉修正后的共同策略，zeroD 是 Lag3D4 训练完仅在评估副本中把 D 置零。评估器会等待缺少的权重，自动跳过已有结果。原始文件 hits 最后一列表示小圆障碍，只有在第 5、6 类才是动障。每个控制步在积分开始、五个物理子步结束以及停驻恢复后检查碰撞。训练和静态验证沿用第 14 轮步末奖励与计分。
- summary.py 中 outcomes 是各场景结果，motion 是配对静障到动障，paired 是模型配对，interaction 是两策略泛化变化量的差。差值均为后者减前者，以百分点表示。maps 中 0 为成功、1 为碰撞、2 为无碰撞超时。地图编号从 0 开始。重复抽样时同编号的所有布局和三个种子始终作为整体。
