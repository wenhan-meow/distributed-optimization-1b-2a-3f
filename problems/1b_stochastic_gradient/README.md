# 1b 随机梯度方法

## 问题

求解带 L2 正则的逻辑回归

\[
\min_{\beta,w}\quad
F(\beta,w)=\frac{1}{n}\sum_{i=1}^{n}
\left[\log(1+e^{z_i})-y_i z_i\right]
+\frac{\lambda}{2}\|w\|_2^2,
\qquad z_i=\beta+x_i^\top w .
\]

标签为 \(y_i\in\{0,1\}\)，截距 \(\beta\) 不参与正则化。主实验使用公开数据 `a9a` 的前 32,560 行（原始 32,561 行；取整到 4 的倍数以保证 1/2/4 个分片等大），\(\lambda=10^{-3}\)。`np.mean` 与梯度定义中的 \(1/n\)、\(1/b\) 都按“平均损失”口径，避免把损失和正则项的相对权重混在一起。

## 实现范围

- **同步小批量 SGD**：每轮每个进程计算一个本地小批量梯度，同步后平均，再更新共享模型。它等于 Local SGD 的 `H=1`。
- **Local SGD**：每个进程从同一模型出发本地执行 `H` 步，然后平均模型。主实验比较 `H=1,4,16`。
- **异步 SGD**：在报告中讨论过期梯度和更新冲突，不把本机多进程当作真实异步网络做性能结论。

主实验固定**每轮全局样本数**为 1024，再把它分给 `P` 个进程；因此改变 `P` 时每个进程的本地批量变小，但每一轮的样本预算不变，这是强扩展性口径。学习率按本地步计数衰减：\(\eta_t=\eta_0/\sqrt{1+t/t_0}\)，其中 \(\eta_0=0.5,t_0=100\)。

## 目录

```text
1b_stochastic_gradient/
├── configs/a9a.yaml
├── scripts/
│   ├── run_experiments.py
│   └── make_figures.py
├── src/sgd_distributed/
│   ├── data.py          # 下载/解析/分片
│   ├── logistic.py      # 目标、梯度、L-BFGS 参考解
│   ├── local_sgd.py     # 串行与多进程训练器
│   ├── experiment.py    # 配置执行、参考值缓存、CSV 输出
│   └── plotting.py      # 矢量图
├── tests/
└── README.md
```

## 运行

从项目目录执行：

```bash
python -m pytest tests -q
python scripts/run_experiments.py --config configs/a9a.yaml
python scripts/make_figures.py --config configs/a9a.yaml
```

`a9a` 不存在时脚本会自动下载并校验 SHA-256，原始文件放在被 `.gitignore` 忽略的 `data/raw/`。快速检查可加：

```bash
python scripts/run_experiments.py --config configs/a9a.yaml \
  --only h4_p2_random --seeds 12345 \
  --summary-output ../../.local/summary.csv \
  --trace-output ../../.local/traces.csv
```

`--serial` 会用单进程顺序模拟多个逻辑工作进程；这种模式只适合数值调试，时间不能当作并行速度。主实验使用 `spawn` 持久工作进程，每个进程通过管道接收模型、执行本地步骤并返回本地模型。

## 指标口径

- 参考值 \(F^\star\)：完整目标上的 L-BFGS-B 高精度解；元数据在 `results/1b_stochastic_gradient/reference.json`。
- 质量：\(F(w)-F^\star\)。只在每 10 个通信轮结束后用完整数据评估，达标阈值为 \(10^{-3}\)。
- `time_to_target`：从优化循环开始到首次达到阈值的累计优化时间，包括本地计算和进程间模型交换，**不包括**进程启动和离线全数据质量检查。
- `wall_time_to_target`：同一过程包含周期性质量检查的实际墙钟时间；`setup_seconds` 单列，避免把一次性启动混入算法比较。
- 通信轮数、通信字节数按 master-worker 的模型交换计：每轮发送共享模型并返回所有本地模型，有效负载为 \(2P(p+1)\times 8\) 字节；`P=1` 时为 0。
- 样本梯度数按所有进程累计的样本数计：`round × H × 全局批量`。
- 诊断量：`final_local_drift_mean` 为每轮平均模型与各本地模型的均方差异的轮平均；`local_drift_at_target` 为达标时的差异。

## 结果

三组主实验各用 3 个训练种子（12345/12346/12347），所有 18 次运行都在 100 个 epoch 的预算内达标。中位数如下（完整数值见 `results/1b_stochastic_gradient/summary.csv`）：

| 运行 | H | P | 分区 | 达标轮数 | 通信量 (MB) | 达标优化时间 (s) | 本地漂移 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| h1_p4_random | 1 | 4 | random | 1690 | 13.41 | 2.47 | 1.7e-6 |
| h4_p4_random | 4 | 4 | random | 430 | 3.41 | 1.45 | 5.5e-6 |
| h16_p4_random | 16 | 4 | random | 110 | 0.87 | 1.07 | 2.0e-5 |
| h4_p1_random | 4 | 1 | random | 420 | 0.00 | 1.51 | 0.0 |
| h4_p2_random | 4 | 2 | random | 430 | 1.71 | 0.99 | 2.0e-6 |
| h4_p4_skew | 4 | 4 | label_skew | 490 | 3.89 | 1.54 | 1.8e-4 |

- 增大 `H` 把通信轮数从 1690 降到 110，模型通信量降了一个数量级以上；达标样本梯度只从约 1.73M 增加到 1.80M。本地步数增加带来的漂移是代价。
- 固定每轮 1024 个样本时，`P=2` 的达标优化时间约为 `P=1` 的 2/3，`P=4` 没有再变快：模型只有 124 维，每轮 IPC 和调度成本抵消了计算切分的收益。
- 标签偏斜分区的平均本地漂移约为随机分区的 30 倍，达标所需轮数和样本数也更高，说明“各分片等大”不等于“各分片同分布”。
- 一次性进程启动时间（`P=2` 约 3.4 s，`P=4` 约 6.7 s）在短任务中不可忽略；报告把它单列，并在解读扩展性时同时给出。

## 当前边界

- 异步 SGD 只有理论与伪代码对比，还没有实现真实的异步调度。
- 进程启动与数据分片传递的开销使短时间实验的总墙钟时间偏大；如果以后把工作进程做成跨实验复用的常驻池，启动成本可以摊薄，但算法级时间口径不变。
- 这组实验只覆盖 `a9a` 与固定四组种子；不把结论外推到其他数据规模、网络或更深的模型。
