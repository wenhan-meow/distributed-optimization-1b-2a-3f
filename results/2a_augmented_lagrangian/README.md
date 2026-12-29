# 2a 结果文件

- `reference.json`：Communities and Crime 上、\(\lambda=0.05\|A^\top b\|_\infty\) 的坐标下降参考解，含数据哈希、目标值、支持集大小、KKT 残差和参考系数。
- `summary.csv`：每个方法 × 进程数 × 分区种子一行。
- `traces.csv`：每 5 次 ADMM 迭代的完整检查点，用于重画质量和对偶/原始残差曲线。
- `../../problems/2a_augmented_lagrangian/scripts/make_figures.py`：从上述 CSV 重新生成图。

列名：

- `reached`：是否同时满足目标差距和约束残差容差。
- `iterations_to_target` / `communication_rounds_to_target`：ADMM 迭代数；`P=1` 时没有跨进程轮次，通信轮数为 0。
- `communication_bytes_to_target`：Consensus 每轮 \(2Pp\) 个浮点数；Sharing 每轮 \(P(2n+1)\) 个浮点数。
- `local_solves_to_target` / `inner_sweeps_to_target`：局部子问题求解次数 / Sharing 的坐标下降扫数。
- `time_to_target`：优化循环的累计墙钟时间，不含进程启动和离线质量检查。
- `setup_seconds`：启动工作进程并传递数据的时间。
- `final_primal_residual`：Consensus 为 \(\max_p\|x_p-z\|_2\)，Sharing 为 \(\|\sum_i A_i x_i-z\|_2\)。
- `final_dual_residual`：按 ADMM 缩放惯例记录的对偶残差，用于诊断；达标判定不使用它。
- `final_gap`：最终目标差距。

复现：

```bash
cd problems/2a_augmented_lagrangian
python scripts/run_experiments.py --config configs/communities.yaml
python scripts/make_figures.py --config configs/communities.yaml
```
