# Final report (NeurIPS 2024 style, ≤ 7 pages + contribution / AI usage / references)

Overleaf: upload `overleaf_upload.zip` (or this folder: `main.tex`, `references.bib`, `neurips_2024.sty`, `figures/`)
as a new project; compiler pdfLaTeX, main document `main.tex`. Local build: `latexmk -pdf main.tex`.

Sources of every number:
- RQ1–3: `../results.csv`, `../model_stats.csv`, main README (branch `main`)
- RQ4 sampling rate: `results/sampling-rate.csv` on `exp/sampling-rate` (text adapted from `report/rq4_sampling_rate.tex` there)
- RQ5 electrodes: `results/channels.csv` on `exp/channels` (text adapted from `report/rq5_channels.tex` there)
- RQ6 training data: `../results/data-efficiency.csv`

Figures are copied from `figures/` on `main` / `exp/data-efficiency` (convergence, rnn_trainability, rq6_data_efficiency),
`exp/sampling-rate` (sampling_rate) and `exp/channels` (channels, channels_pairs; the latter is not used yet).

Open items are marked `\todo{...}` (red in the PDF): author names / emails, contribution and AI-usage statements.
