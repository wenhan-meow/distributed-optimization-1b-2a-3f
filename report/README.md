# 算法说明

最终 PDF 为 `main.pdf`，由唯一的源文件 `main.tex` 编译得到。正文、6 张矢量图和 4 条参考文献都在 `main.tex` 中；图是内嵌的 PGF 矢量代码，没有外部 PDF 或图片文件，也没有外部 `.bib`。

## 编译

需要 XeLaTeX、latexmk 和 pgf。Windows 下可以直接运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\report\build.ps1
```

也可以在自己的终端进入 `report/` 后手动执行：

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex
```

图中的数据由各题目的脚本从 `results/` 下的 CSV 得到，绘图使用相同的绘图函数；最终矢量代码已内嵌在 `main.tex`。各题目的生成命令见对应目录的 `README.md`，结果文件说明见 `results/<题目>/README.md`。

代码仓库：<https://github.com/wenhan-meow/distributed-optimization-1b-2a-3f>
