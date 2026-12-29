# 1b 结果文件

- `reference.json`：`a9a` 前 32,560 行、\(\lambda=10^{-3}\) 下的 L-BFGS-B 参考解，含数据哈希、目标值、梯度范数和参考权重。
- `summary.csv`：每个配置 × 训练种子一行。所有主要指标都在这里；`time_to_target` 是算法优化时间（本地计算 + 通信），`wall_time_to_target` 还包含周期性全数据质量检查，`setup_seconds` 是进程启动和数据分片传递时间。
- `traces.csv`：每个质量检查点的完整轨迹，用于重画“质量—时间”和“质量—计算量”图。
- `../../problems/1b_stochastic_gradient/scripts/make_figures.py`：从上述 CSV 重新生成图。

列名：

- `reached`：是否在预算内达标；未达标时 `*_to_target` 为空。
- `rounds_to_target` / `local_steps_to_target`：通信轮数 / 本地步数。
- `sample_gradients_to_target`：所有进程累计的样本梯度数。
- `communication_rounds_to_target` / `communication_bytes_to_target`：同步轮数与模型交换有效负载。
- `final_local_drift_mean`：所有轮次上，工作进程本地模型相对轮末平均模型的均方差异的平均值。
- `local_drift_at_target`：达标检查时的本地漂移。
- `setup_seconds`：启动工作进程并传递数据分片的时间。

复现：

```bash
cd problems/1b_stochastic_gradient
python scripts/run_experiments.py --config configs/a9a.yaml
python scripts/make_figures.py --config configs/a9a.yaml
```
