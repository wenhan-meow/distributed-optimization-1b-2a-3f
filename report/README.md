# 算法说明与实验报告

最终 PDF 为 `main.pdf`，由 `main.tex` 编译得到。报告正文按章节拆到 `sections/`，图只放脚本生成的 PDF 矢量图到 `figures/`，参考文献在 `references.bib`。

当前 1b 小节与 1b 实验已经写完；2a、3f 仍是章节骨架，最终 PDF 在全部结果完成后生成并提交。

## 编译

需要 XeLaTeX、latexmk 和 BibTeX。Windows 下可以直接运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\report\build.ps1
```

也可以在自己的终端中进入 `report/` 手动执行：

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex
```

图由各题目的脚本从 `results/` 下的 CSV 重新生成，不使用位图或手工编辑的图片。
