# Paper

`main.tex` is the manuscript. Build with any TeX distribution that has pgfplots:

```
latexmk -pdf main.tex
```

The node tables `tab_ML4n88d.tex` and `tab_ML5n129q.tex` are generated from the certified element files by `python make_tables.py`. Every number in the text comes from `../FINDINGS.md` (F1–F32) and the files it cites.
