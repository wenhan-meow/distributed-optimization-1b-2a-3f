# 2a 增广拉格朗日与算子分裂

## 问题

求解 Lasso

\[
\min_{x}\quad \frac{1}{2}\|Ax-b\|_2^2+\lambda\|x\|_1 .
\]

数据使用 UCI 的 **Communities and Crime** 回归基准：1,994 行、122 个预测变量。前 5 列是标识符，最后一列是目标；`?` 用列中位数填补。特征列中心化并缩放到单位 L2 范数，目标也中心化并缩放到单位 L2 范数。因此 \(A^\top A\) 的对角线为 1，问题不带截距。取
\[
\lambda = 0.05\,\|A^\top b\|_\infty = 0.036921190103522336,
\]
集中式参考最优值为 \(F^\star=0.212595960265011\)（19 个非零系数）。

同一个问题有两种适合分布式的分裂：按样本分片（Consensus ADMM）和按特征分片（Sharing ADMM）。两种方式使用同一份数据、同一目标、同一容差和同一初始点 \(x=0,z=0,u=0\)。

## Consensus ADMM（行分片）

每个进程 \(p\) 保存 \(A_p,b_p\)。引入一致性约束 \(x_p=z\)：

\[
\min_{\{x_p\},z}\;
\sum_{p=1}^{P}\frac{1}{2}\|A_p x_p-b_p\|_2^2+\lambda\|z\|_1
\quad\text{s.t.}\quad x_p=z .
\]

更新为

\[
x_p^{k+1}=\arg\min_{x_p}\frac12\|A_p x_p-b_p\|_2^2
+\frac{\rho}{2}\|x_p-z^k+u_p^k\|_2^2,
\]

\[
z^{k+1}=\operatorname{soft}_{\lambda/(\rho P)}
\left(\frac1P\sum_p(x_p^{k+1}+u_p^k)\right),
\qquad
u_p^{k+1}=u_p^k+x_p^{k+1}-z^{k+1}.
\]

局部 \(x_p\) 更新是一个闭式线性求解，可以用 Cholesky 分解缓存；实现中协调者保存 \(z,u_p\)，每轮只向工作进程发送 \(z-u_p\)，收回 \(x_p\)。每轮交换 \(2Pp\) 个浮点数。全局同步发生在收集所有 \(x_p\) 之后。

## Sharing ADMM（列分片）

每个进程 \(i\) 保存 \(A_i\) 的一段列和完整 \(b\)，维护局部变量 \(x_i\)。令

\[
g(z)=\frac12\|z-b\|_2^2,\qquad
f_i(x_i)=\lambda\|x_i\|_1,
\]

则问题写成

\[
\min_{\{x_i\},z}\;
\sum_i f_i(x_i)+g\left(\sum_i A_i x_i\right)
\quad\Longleftrightarrow\quad
\sum_i A_i x_i-z=0 .
\]

并行形式的更新为

\[
x_i^{k+1}=\arg\min_{x_i}
\lambda\|x_i\|_1+\frac{\rho}{2}
\left\|A_i x_i+\sum_{j\ne i}A_j x_j^k-z^k+u^k\right\|_2^2,
\]

\[
z^{k+1}=\frac{b+\rho\left(\sum_i A_i x_i^{k+1}+u^k\right)}{1+\rho},
\qquad
u^{k+1}=u^k+\sum_i A_i x_i^{k+1}-z^{k+1}.
\]

令 \(s^k=\sum_i A_i x_i^k\)。协调者只需广播 \(q^k=z^k-u^k-s^k\)；工作进程计算 \(c_i^k=q^k+s_i^k\)，求解局部 Lasso
\[
\min_{x_i}\ \frac12\|A_i x_i-c_i^k\|_2^2+\frac{\lambda}{\rho}\|x_i\|_1,
\]
再返回 \(s_i^{k+1}=A_i x_i^{k+1}\) 和 \(\|x_i^{k+1}\|_1\)。每轮交换 \(2Pn+P\) 个浮点数，通信维度是样本数 \(n\)，而不是特征数 \(p\)。

局部 Lasso 用带热启动的循环坐标下降求解，内层停止容差为 \(10^{-8}\)。这里采用的是 **Jacobi 型并行共享更新**：更新 \(x_i\) 时使用其他块的上一轮值。报告会说明它与顺序块更新在收敛条件上的区别。

## 目录

```text
2a_augmented_lagrangian/
├── configs/communities.yaml
├── scripts/
│   ├── run_experiments.py
│   └── make_figures.py
├── src/admm_distributed/
│   ├── data.py          # 下载、清洗、归一化、行列分片
│   ├── lasso.py         # 目标、坐标下降、高精度参考解
│   ├── admm.py          # consensus/sharing，串行与多进程
│   ├── experiment.py
│   └── plotting.py
├── tests/
└── README.md
```

## 运行

从项目目录执行：

```bash
python -m pytest tests -q
python scripts/run_experiments.py --config configs/communities.yaml
python scripts/make_figures.py --config configs/communities.yaml
```

首次运行会下载并校验 `communities.data`，原始文件放在被忽略的 `data/raw/`。快速检查可加 `--only consensus_p4 --seeds 2026 --serial`，或把输出重定向到 `.local/`。

## 指标口径

- 参考值 \(F^\star\)：完整目标上的坐标下降高精度解；元数据在 `results/2a_augmented_lagrangian/reference.json`。
- 质量：\(F(x)-F^\star\)。Consensus 用共享模型 \(z\) 评估；Sharing 用局部块的拼接 \(x\) 评估。
- 可行性：Consensus 用 \(\max_p\|x_p-z\|_2\)；Sharing 用 \(\|\sum_iA_i x_i-z\|_2\)。
- 达标条件：目标差距 \(\le 10^{-3}\) 且约束残差 \(\le 10^{-4}\)。
- `time_to_target`：从优化循环开始到首次达标检查的累计优化时间，包含本地求解和进程间模型交换，不包含进程启动和离线质量检查；`wall_time_to_target` 和 `setup_seconds` 单列。
- `communication_bytes_to_target`：Consensus 每轮每个工作进程发送一个 \(p\) 维向量、接收一个 \(p\) 维向量；Sharing 每轮发送一个 \(n\) 维向量、接收一个 \(n\) 维向量和一个标量。
- 计算量：`local_solves_to_target` 为局部子问题求解次数；`inner_sweeps_to_target` 为 Sharing 的坐标下降扫数（Consensus 为 0）。
- 诊断量：`final_primal_residual`（约束残差）、`final_dual_residual`（按 ADMM 缩放的定义记录）以及相邻两轮模型/预测的变化。

## 结果

三组主实验各用 3 个分区种子（2026–2028）；18 次运行全部达标。表中为中位数，时间不含进程启动；完整数据见 `results/2a_augmented_lagrangian/summary.csv`。

| 运行 | P | 达标迭代 | 通信量 (MB) | 局部求解 | 内层扫数 | 优化时间 (s) | 最终约束残差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| consensus_p1 | 1 | 45 | 0.00 | 45 | 0 | 0.004 | 7.06e-5 |
| consensus_p2 | 2 | 85 | 0.33 | 170 | 0 | 0.043 | 2.48e-5 |
| consensus_p4 | 4 | 165 | 1.29 | 660 | 0 | 0.120 | 8.09e-6 |
| sharing_p1 | 1 | 35 | 0.00 | 35 | 3425 | 1.807 | 5.07e-5 |
| sharing_p2 | 2 | 45 | 2.87 | 90 | 4006 | 0.757 | 8.06e-5 |
| sharing_p4 | 4 | 50 | 6.38 | 200 | 4615 | 0.407 | 8.60e-5 |

- 在 \(P=4\) 时，Consensus 需要更多轮（165 对 50），但每轮通信量小得多（1.29 MB 对 6.38 MB），优化时间中位数约 0.12 s 对 0.41 s。原因是 Sharing 每轮传 \(n=1994\) 维残差，而 Consensus 只传 \(p=122\) 维模型；数据形状决定了哪种分裂更划算。
- Sharing 的每一轮都要求解局部 Lasso；表中 4,615 次坐标下降扫数分布在 200 次局部求解中。因此“局部子问题求解次数越少越快”并不成立，必须同时看内层工作量。
- 固定 \(\rho=5\) 时，Consensus 的达标轮数随 \(P\) 增加（本地 \(A_p^\top A_p\) 变小），时间也增加；Sharing 则因为特征块变小而加快。但这个实验的控制变量是分裂方式，不是最优调参。
- \(\rho=5\) 在两种方法中统一使用。预实验中更小的 \(\rho\) 会让 Jacobi 分享更新失稳，而 Consensus 的收敛也会随分片数改变；报告把 \(\rho\) 固定项和一次性的 Python 进程启动开销如实单列，避免把实现开销误写成算法优势。
- 一次性启动时间（`P=2` 约 3.0 s，`P=4` 约 5.7 s）远大于这个小型问题的优化时间；若按端到端时间计，两个或四个进程都不会带来好处。这属于本机多进程实现的启动与数据传递成本，不是 ADMM 的通信复杂度。

## 当前边界

- 没有实现真实的异步 ADMM、图形式 ADMM 或 Douglas–Rachford 代码；它们只在报告中对比。
- 主实验使用统一 \(\rho\) 以隔离分裂方式；没有对每个 \(P\) 单独调节 \(\rho\) 或做自适应罚参数。
- 参考解和局部解都使用坐标下降，数值结果依赖停止容差；目标差距和可行性残差阈值固定，不能把这些结论外推到更严格的容差。
