# 数据说明

主实验使用 LIBSVM 数据页面的 `a9a` 公开二分类训练集：

- 地址：<https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a>
- SHA-256：`F5D5FFD8D865FF41328E7EE043E4B020816914FF6843FF15B98905DDBEDCE906`
- 原始规模：32,561 行、123 个 0/1 特征、标签 `-1/+1`。

仓库不提交原始数据文件。`problems/1b_stochastic_gradient` 的脚本会在 `data/raw/a9a` 不存在时自动下载并校验哈希。所有 1b 实验使用前 32,560 行（可被 1、2、4 整除，保证各分片样本数相同），把标签映射到 `{0,1}`，并增加一个不参与正则化的截距。

`a9a` 来自 UCI 的 Adult 数据，经过 LIBSVM 的预处理。它是随机梯度方法常用的公开基准，适合本报告中与逻辑回归、样本梯度计数和通信轮数有关的比较。

## 2a：Communities and Crime

2a 使用 UCI 的 Communities and Crime 回归数据集：

- 地址：<https://archive.ics.uci.edu/ml/machine-learning-databases/communities/communities.data>
- SHA-256：`09E0B5C07EAE24C1EFAB19B2EDEE05E160E7F5743B6F31E31EEC3D73624DA2EA`
- 原始规模：1,994 行、128 列；前 5 列是标识符，中间 122 列是数值预测变量，最后一列是 `ViolentCrimesPerPop` 目标。
- 缺失值（`?`）用对应列的数值中位数填补。
- 特征列中心化后除以各自的 L2 范数；目标中心化后除以自身的 L2 范数。这样 \(A^\top A\) 的对角线为 1，Lasso 的幅值不依赖原始单位。

仓库同样不提交原始数据。`problems/2a_augmented_lagrangian` 的脚本会在 `data/raw/communities.data` 不存在时自动下载并校验哈希。

1b 和 2a 的参考最优值分别缓存在各自 `results/*/reference.json` 中，并保存数据哈希、正则化系数、求解细节和参考权重，便于复核。
