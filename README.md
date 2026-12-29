# 分布式优化算法课程项目

**GitHub 仓库**：<https://github.com/wenhan-meow/distributed-optimization-1b-2a-3f>

本项目对应线性规划课程大作业，覆盖三个算法类别：**1b 随机梯度方法**、**2a 增广拉格朗日与算子分裂**、**3f 多阶段随机优化**。目标是用尽可能简洁的篇幅说明算法的拆分依据、需要协调的步骤，并用可复现实验支撑结论。

## 选题与方法

| 编号 | 算法类别 | 实现与对比 | 报告中的变体讨论 |
| --- | --- | --- | --- |
| 1b | Stochastic gradient methods | 同步小批量 SGD、Local SGD（周期性模型平均） | 异步 SGD、不同本地步数 `H` |
| 2a | Augmented Lagrangian and operator splitting | 数据分片的 Consensus ADMM、特征分片的 Sharing ADMM | 图形式 ADMM、Douglas–Rachford 分裂 |
| 3f | Multistage stochastic optimization | 同步并行 SDDP（前向采样 + 后向割生成） | 异步割共享及其风险 |

三类问题使用同一套性能口径：达标时间、达标计算量、达标通信量、进程数扩展性，以及一个解释性能差异的诊断指标。

## 最终交付

- 一份简洁的算法说明：`report/main.pdf`（LaTeX 源码在 `report/`）。
- 三套可独立运行的代码：
  - `problems/1b_stochastic_gradient/`
  - `problems/2a_augmented_lagrangian/`
  - `problems/3f_multistage_sddp/`
- 完整实验配置、结果数据与运行说明。

## 仓库结构

```text
.
├── README.md
├── requirements.txt
├── report/
│   ├── main.tex                # 最终 PDF 的 LaTeX 入口
│   ├── main.pdf                # 最终报告
│   ├── sections/               # 分章节正文
│   ├── figures/                # 报告中的矢量图
│   └── references.bib          # 参考文献
├── problems/
│   ├── 1b_stochastic_gradient/
│   ├── 2a_augmented_lagrangian/
│   └── 3f_multistage_sddp/
├── data/                       # 数据下载说明；原始数据不入库
└── results/                    # CSV、参考值与结果说明
```

早期草稿只保留在本地 `archive/`，不进入最终仓库。

每个题目目录都按相同方式组织：`src/` 放算法实现，`configs/` 放实验配置，`scripts/` 放入口脚本，`tests/` 放数值正确性检查，`README.md` 说明问题、运行方式和指标。

## 快速验证

在仓库根目录安装依赖后，先跑三套题目的数值/多进程测试：

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

当前测试为 36 项（1b 14 项、2a 14 项、3f 8 项）。
