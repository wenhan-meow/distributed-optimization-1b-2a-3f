# 结果目录

每个题目一个子目录。约定如下：

```text
results/
├── 1b_stochastic_gradient/
│   ├── summary.csv       # 每次运行的配置、指标与达标标记
│   └── curves.csv        # 每个检查点的目标值、计算量、通信量
├── 2a_augmented_lagrangian/
└── 3f_multistage_sddp/
```

- 提交到 Git 的是小体积 CSV、配置摘要和最终矢量图。
- 中间检查点、模型快照、缓存数据放在 `results/runs/`，已被 `.gitignore` 忽略。
- 每个结果文件都记录随机种子、进程数和运行命令，保证报告中的数字可以追溯。
- 报告只引用 `summary.csv` 与对应图；文章中的结论必须能从这些文件复算。
