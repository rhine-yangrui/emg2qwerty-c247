# Final report (NeurIPS 2024 style)

Build: `latexmk -pdf main.tex` (pdfLaTeX), or upload `main.tex`, `references.bib`, `neurips_2024.sty` and `figures/`
to Overleaf. Main text ≤ 7 pages; contribution / AI usage statements and references are excluded from the limit.

Sources of every number:
- RQ1–3 (architecture, trainability, time resolution): `../results.csv`, `../model_stats.csv`
- RQ4 sampling rate: `../results/sampling-rate.csv`, `../results/sampling-rate-analysis.json`
- RQ5 electrodes: `../results/channels.csv`, `../results/channel_analysis/`
- RQ6 training data: `../results/data-efficiency.csv`

Figures are copies of `../figures/` (`channels_pairs` is not used in the text).
`rq4_sampling_rate.tex` and `rq5_channels.tex` are the longer per-study drafts that sections 3.3 and 3.4 were condensed from.
