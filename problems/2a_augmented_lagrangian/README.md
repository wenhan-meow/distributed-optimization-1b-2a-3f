# 2a 增广拉格朗日与算子分裂

## 问题

求解 Lasso

\[
\min_{x}\quad \frac{1}{2}\|Ax-b\|_2^2+\lambda\|x\|_1 .
\]

同一个问题有两种适合分布式的分裂方式：按样本分片（Consensus ADMM）和按特征分片（Sharing ADMM）。两种方式共享同一组数据、同一目标函数和同一容差，因此结果可以直接比较。

## Consensus ADMM（行分片）

每个进程 \(p\) 保存 \(A_p,b_p\)，并维护局部变量 \(x_p\)。引入一致性约束 \(x_p=z\)：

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

局部 \(x_p\) 更新是一个闭式线性求解，可以用 Cholesky 分解缓存。同步点是一轮中所有 \(x_p\) 完成之后；\(z\) 更新需要收集所有局部变量。

## Sharing ADMM（列分片）

每个进程 \(p\) 保存 \(A_p\) 的一段列和完整标签 \(b\)，维护局部变量 \(x_p\)。令

\[
g(z)=\frac12\|z-b\|_2^2,\qquad
f_p(x_p)=\lambda\|x_p\|_1,
\]

则问题写成

\[
\min_{\{x_p\},z}\;
\sum_p f_p(x_p)+g\left(\sum_p A_p x_p\right)
\quad\Longleftrightarrow\quad
\sum_p A_p x_p-z=0 .
\]

并行形式的更新为

\[
x_p^{k+1}=\arg\min_{x_p}
\lambda\|x_p\|_1+\frac{\rho}{2}
\left\|A_p x_p+\sum_{j\ne p}A_j x_j^k-z^k+u^k\right\|_2^2,
\]

\[
z^{k+1}=\frac{b+\rho\left(\sum_p A_p x_p^{k+1}+u^k\right)}{1+\rho},
\qquad
u^{k+1}=u^k+\sum_p A_p x_p^{k+1}-z^{k+1}.
\]

这里 \(x_p\) 更新是一个小规模 Lasso 子问题，用带热启动的 FISTA 求解。与 Consensus 不同，每一步要归约的是样本维的向量 \(A_p x_p\)，而 Consensus 归约的是特征维的模型 \(x_p\)。报告会明确这一点，并按实际通信维度计算字节数，不把两种通信量混为一谈。

> 说明：Sharing 更新使用上一轮其他块的 \(A_j x_j^k\)，是 Jacobi 型并行形式；报告会讨论它与顺序块更新在收敛性上的区别。

## 目录约定

```text
2a_augmented_lagrangian/
├── configs/
├── scripts/
├── src/admm_distributed/
├── tests/
└── README.md
```

## 质量与指标

- 参考值：同一 Lasso 问题由集中式高精度求解器给出的最优目标值。
- 最优性：目标差距 \(F(x)-F^\star\)。
- 可行性：Consensus 检查 \(\max_p\|x_p-z\|_2\)；Sharing 检查 \(\|\sum_p A_p x_p-z\|_2\)。
- 达标条件：目标差距和可行性残差同时低于容差。
- 达标时间、局部子问题求解次数、矩阵向量乘法次数、通信轮数与实际算法级字节数。
- 诊断量：原始残差与对偶残差随迭代的变化；另报告相邻两轮的模型变化。
- 扩展性：固定问题规模，比较 `P=1,2,4`。

## 计划入口

- Consensus：`scripts/run_consensus.py --config configs/<name>.yaml`
- Sharing：`scripts/run_sharing.py --config configs/<name>.yaml`
- 数值测试：`pytest tests`

实现完成后补充实际命令、超参数和结果位置。

## 当前状态

两种分裂的数学形式与指标已确定，算法代码和结果待下一阶段填入。
