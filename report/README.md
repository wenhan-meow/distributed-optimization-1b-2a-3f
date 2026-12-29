# 算法说明与实验报告

最终 PDF 为 `main.pdf`，由 `main.tex` 编译得到。报告正文按章节拆到 `sections/`，图只放脚本生成的 PDF 矢量图到 `figures/`，参考文献在 `references.bib`。

## 编译

需要 XeLaTeX、latexmk 和 BibTeX。Windows 下可以直接运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\report\build.ps1
```

也可以在自己的终端中进入 `report/` 手动执行：

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex
```

报告当前只包含章节骨架；正文、结果和图在后续阶段补入。最终提交时 `main.pdf` 会随源码一起进入仓库。
