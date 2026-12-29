# 数据说明

主实验使用 LIBSVM 数据页面的 `a9a` 公开二分类训练集：

- 地址：<https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a>
- SHA-256：`F5D5FFD8D865FF41328E7EE043E4B020816914FF6843FF15B98905DDBEDCE906`
- 原始规模：32,561 行、123 个 0/1 特征、标签 `-1/+1`。

仓库不提交原始数据文件。`problems/1b_stochastic_gradient` 的脚本会在 `data/raw/a9a` 不存在时自动下载并校验哈希。所有 1b 实验使用前 32,560 行（可被 1、2、4 整除，保证各分片样本数相同），把标签映射到 `{0,1}`，并增加一个不参与正则化的截距。

`a9a` 来自 UCI 的 Adult 数据，经过 LIBSVM 的预处理。它是随机梯度方法常用的公开基准，适合本报告中与逻辑回归、样本梯度计数和通信轮数有关的比较。

参考最优值缓存在 `results/1b_stochastic_gradient/reference.json`，其中同时保存了数据哈希、正则化系数、梯度范数和参考权重，便于复核。
