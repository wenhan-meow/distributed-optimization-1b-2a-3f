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
│   └── references.bib          # 参考文献
├── problems/
│   ├── 1b_stochastic_gradient/ # 已实现
│   ├── 2a_augmented_lagrangian/ # 已实现
│   └── 3f_multistage_sddp/
├── data/                       # 数据下载说明；原始数据不入库
├── results/                    # CSV、参考值与图
└── scripts/                    # 跨题目的构建脚本
```

早期草稿只保留在本地 `archive/`，不进入最终仓库。

每个题目目录都按相同方式组织：`src/` 放算法实现，`configs/` 放实验配置，`scripts/` 放入口脚本，`tests/` 放数值正确性检查，`README.md` 说明问题、运行方式和指标。

## 快速验证

在仓库根目录安装依赖后，先跑三套题目的数值/多进程测试：

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

当前测试为 36 项（1b 14 项、2a 14 项、3f 8 项）。主实验分别用各题目目录中的脚本重跑；命令和预期时间见对应的 `README.md`。报告 `report/main.pdf` 由 `report/main.tex` 编译生成，所有图可以从已保存的 CSV 重新生成，不需要重新跑主实验。

## 当前状态

- [x] 课程要求与三个选题确认
- [x] 多阶段计划与仓库结构
- [x] 1b 实现、实验与报告小节
- [x] 2a 实现、实验与报告小节
- [x] 3f 实现、实验与报告小节
- [x] 统一图表与报告正文
- [x] PDF 编译、要求自查与 GitHub 发布

1b 已有 3 个种子的完整结果、3 张矢量图、14 项测试和报告内容。关键结论：`H=16` 把通信轮数从 1690 降到 110，模型通信量降为约 1/15，达标时间中位数从 2.47 s 降到 1.07 s；本地漂移从 `1.7e-6` 增到 `2.0e-5`。固定每轮 1024 样本时，`P=2` 约快 1.53 倍，`P=4` 因进程间通信和调度开销不再变快。详见报告第 5.2 节与 `problems/1b_stochastic_gradient/README.md`。

2a 已有完整结果、4 张矢量图、14 项测试和报告内容。在 Communities and Crime 上，18 次运行全部达标；`P=4` 时 Consensus 的达标迭代数为 165、优化时间约 0.12 s，Sharing 为 50 次迭代、约 0.41 s。Sharing 每轮交换 1,994 维预测，Consensus 每轮只交换 122 维模型，因此累计通信量为 6.38 MB 对 1.29 MB。数据形状决定分裂方式，详见报告第 5.3 节与 `problems/2a_augmented_lagrangian/README.md`。

3f 已有同步并行 SDDP 实现、3 张矢量图、8 项测试和报告内容。实例为 6 阶段、729 条需求路径，精确最优值为 1220.0；9 次运行全部在 3% 相对差距目标下达标。每阶段每个方向只加入一个平均期望割，最终得到 55 个割；`P=1/2/4` 的达标优化时间中位数为 78.1/30.9/13.6 s，`P=4` 相对 `P=1` 约 5.7 倍加速。这些数字及上下界、割数量、阶段 LP 次数和通信口径见报告第 5.4 节与 `problems/3f_multistage_sddp/README.md`。

所有数字、图表和结论都由本仓库中的脚本生成；3f 的精确对照、上下界和启动时间均已保存在结果文件中。
