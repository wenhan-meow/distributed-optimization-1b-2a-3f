# 分布式优化算法课程项目

**GitHub 仓库**：<https://github.com/wenhan-meow/distributed-optimization-1b-2a-3f>

本项目对应线性规划课程大作业，覆盖三个算法类别：**1b 随机梯度方法**、**2a 增广拉格朗日与算子分裂**、**3f 多阶段随机优化**。目标是用尽可能简洁的篇幅说明算法为什么这样拆分、哪些步骤必须协调，并用可复现实验支撑结论。

## 选题与方法

| 编号 | 算法类别 | 实现与对比 | 报告中的变体讨论 |
| --- | --- | --- | --- |
| 1b | Stochastic gradient methods | 同步小批量 SGD、Local SGD（周期性模型平均） | 异步 SGD、不同本地步数 `H` |
| 2a | Augmented Lagrangian and operator splitting | 数据分片的 Consensus ADMM、特征分片的 Sharing ADMM | 图形式 ADMM、Douglas–Rachford 分裂 |
| 3f | Multistage stochastic optimization | 同步并行 SDDP（前向采样 + 后向割生成） | 异步割共享及其风险 |

三类问题使用同一套性能口径：达标时间、达标计算量、达标通信量、进程数扩展性，以及一个解释性能差异的诊断指标。

## 最终交付

- 一份简洁的算法说明与实验报告：`report/main.pdf`（LaTeX 源码在 `report/`）。
- 三套可独立运行的代码：
  - `problems/1b_stochastic_gradient/`
  - `problems/2a_augmented_lagrangian/`
  - `problems/3f_multistage_sddp/`
- 完整实验配置、结果数据、矢量图与运行说明。
- 当前项目的 GitHub 仓库链接（发布阶段填写在本文件与报告首页）。
- 课程要求对照表：`docs/requirements.md`；分阶段计划：`docs/plan.md`。

## 仓库结构

```text
.
├── README.md
├── requirements.txt
├── docs/
│   ├── plan.md                 # 阶段目标、范围与验收条件
│   └── requirements.md         # 老师要求逐条对照
├── report/
│   ├── main.tex                # 最终 PDF 的 LaTeX 入口
│   ├── sections/               # 分章节正文
│   ├── figures/                # 矢量图（PDF）
│   └── references.bib          # 参考文献（后续加入）
├── problems/
│   ├── 1b_stochastic_gradient/
│   ├── 2a_augmented_lagrangian/
│   └── 3f_multistage_sddp/
├── results/                    # 可提交的小体积 CSV 与图片
└── scripts/                    # 跨题目的构建、汇总脚本
```

早期草稿只保留在本地 `archive/`，不进入最终仓库。

每个题目目录都按相同方式组织：`src/` 放算法实现，`configs/` 放实验配置，`scripts/` 放入口脚本，`tests/` 放数值正确性检查，`README.md` 说明问题、运行方式和指标。

## 当前状态

- [x] 课程要求与三个选题确认
- [x] 多阶段计划与仓库结构
- [ ] 1b 实现与实验
- [ ] 2a 实现与实验
- [ ] 3f 实现与实验
- [ ] 统一图表与报告正文
- [ ] PDF 编译、要求自查与 GitHub 发布

> 本仓库在实现完成前只展示骨架，不包含虚构的实验结果。所有数字、图表和结论都将由本仓库中的代码生成并可复现。
