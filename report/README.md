# 算法说明

最终 PDF 为 `main.pdf`，由 `main.tex` 编译得到。报告正文按章节拆到 `sections/`，图只放脚本生成的 PDF 矢量图到 `figures/`，参考文献在 `references.bib`。1b、2a、3f 三节的算法说明已完成，数值实验放在第 4 节。

## 编译

需要 XeLaTeX、latexmk 和 BibTeX。Windows 下可以直接运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\report\build.ps1
```

也可以在自己的终端进入 `report/` 后手动执行：

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex
```

图由各题目的脚本从 `results/` 下的 CSV 重新生成，不使用位图或手工编辑的图片。各题目的生成命令见对应目录的 `README.md`；结果文件说明见 `results/<题目>/README.md`。

代码仓库：<https://github.com/wenhan-meow/distributed-optimization-1b-2a-3f>
