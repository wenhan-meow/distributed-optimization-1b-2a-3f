# 3f 结果文件

- `exact.json`：6 阶段、3 个需求结果、729 条路径的完整场景树确定性等价 LP 的精确最优值，并把实例参数一起保存。
- `summary.csv`：3 个进程数 × 3 个种子，每行一次运行。
- `traces.csv`：每个 SDDP 迭代的下界、割数量、阶段 LP 数量和计算时间；上界只在每 5 轮和最后一轮出现。
- `../../problems/3f_multistage_sddp/scripts/make_figures.py`：从这些 CSV 重新生成图。

列名：

- `final_lower_bound` / `final_upper_bound`：割模型下界和当前最好策略的精确期望成本。上界在有限树上枚举全部 729 条路径，不是抽样。
- `final_relative_gap`：\((U-L)/\max(1,|U|)\)。
- `relative_gap_at_target`：达标时的相对差距。
- `cut_count_at_target` / `final_cut_count`：阶段 \(2,\ldots,T\) 的割总数。
- `stage_lp_solves_to_target` / `final_stage_lp_solves`：包括前向、后向、下界和精确上界评估。
- `time_to_target`：从优化循环开始到首次达到 3% 目标的时间；包含上界评估，不包含进程启动。
- `setup_seconds`：进程启动时间。
- `communication_rounds` / `communication_bytes`：同步轮数，以及协调者广播割参数的有效负载；不是全部 IPC 字节数。
- `lower_bound_vs_exact_relative` / `upper_bound_vs_exact_relative`：最终上下界相对精确最优值的偏差。

复现：

```bash
cd problems/3f_multistage_sddp
python scripts/run_experiments.py --config configs/sddp.yaml
python scripts/make_figures.py --config configs/sddp.yaml
```
