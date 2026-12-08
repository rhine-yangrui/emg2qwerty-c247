# C147/C247 Final Project (Fall 2026) — emg2qwerty

Keystroke decoding from wrist sEMG, single subject **#89335547**, built on Meta's
[emg2qwerty](https://arxiv.org/abs/2410.20081). **Due 2026-12-07.**
Course requirement: ≥1 recurrent model vs. the TDS baseline (RQ1–3) + ≥1 extra direction (RQ4–6).

## Research questions

| RQ | Question | Model | Where |
|---|---|---|---|
| 1 | Which encoder decodes best, at what cost, and why? | TDS, RNN/LSTM/GRU, Transformer (± conv front end) | `main` |
| 2 | Why do vanilla RNNs and plain Transformers fail to train? | vanilla RNN, Transformer | `main` |
| 3 | How fine a time resolution does the sequence model need? | CNN+LSTM / CNN+Transformer, stride 1–16 | `main` |
| 4 | How much input bandwidth (sampling rate) is needed? | anchor | `exp/sampling-rate` |
| 5 | How many electrodes, and which hand? | anchor | `exp/channels` |
| 6 | How much training data is needed? | anchor | `exp/data-efficiency` |

All CERs below are **test CER %, greedy decoding, seed 1501, 40 epochs** unless stated. Every run is a row in
`results.csv`; params / FLOPs / test-time context of every model are in `model_stats.csv`.
Phase-1 logs and checkpoints: `nndl-vm3:~/emg2qwerty/logs/phase1/<run>`.

### RQ1 — Architecture comparison

Main table: **100 epochs, seeds 1501/1502/1503**, test CER mean ± std. Beam+LM parameters tuned per model on the
whole val session (seed 1501), then fixed for the other seeds.

| Model | greedy | beam+LM (lm_weight, bonus) | params (M) | MFLOPs / s EMG | test-time context |
|---|---|---|---|---|---|
| **CNN+Transformer, stride 4** | **13.72 ± 0.44** | **7.06 ± 0.24** (2, 3) | 6.40 | 792 | 5.1 s chunk |
| CNN+biLSTM, stride 4 | 14.48 ± 0.51 | 8.60 ± 0.54 (2, 2) | 6.92 | 710 | whole session |
| biLSTM (no front end, 125 Hz) | 16.31 ± 0.75 | 8.66 ± 0.46 (2, 3) | 4.56 | 1339 | whole session |
| TDS (baseline) | 21.72 ± 0.17 | 13.86 ± 0.14 (2, 3) | 5.29 | 1981 | past 1 s |
| CNN+TDS, stride 4 | 22.22 ± 0.12 | 13.71 ± 0.38 (2, 3) | 7.60 | 768 | past 0.93 s |
| CNN+uni-LSTM, stride 4 (seed 1501) | 18.80 | 10.87 (2, 3) | 4.62 | 567 | past only, 5.1 s chunks |
| CNN+uni-LSTM h448, stride 4, param-matched (seed 1501) | 18.35 | 11.56 (3, 4) | 6.98 | 714 | past only, 5.1 s chunks |

The causal models are tested in 5.1 s chunks with ~1 s warm-up (`--chunk 160:30`), as a streaming system would run
them; on whole sessions they drift (below). All other rows use their default test protocol.

**Encoder × front end** (greedy / beam+LM, 3 seeds):

| | 125 Hz input (no front end) | CNN front end, stride 4 (31.25 Hz) |
|---|---|---|
| TDS | 21.72 / 13.86 | 22.22 / 13.71 |
| biLSTM | 16.31 / 8.66 | 14.48 / 8.60 |

What explains the gap between the recurrent/attention models and TDS:

- **The encoder, not the front end.** On the same 125 Hz input a plain biLSTM beats TDS by 5.4 points greedy and
  5.2 with the LM. The conv front end adds nothing to TDS, and to the biLSTM only 1.8 greedy and nothing after the
  LM. At 40 epochs the front end looked like a 4.6-point gain (biLSTM 22.33 → CNN+biLSTM s4 17.70): that was mostly
  convergence speed. With 4× shorter sequences, CNN+biLSTM reaches val 20 at epoch 32 vs 52 for the plain biLSTM
  (`figures/convergence.pdf`); at epoch 40 the plain biLSTM (val 23.4) is still level with TDS (22.9).
- **Not long context.** The biLSTM only needs ~1 s on each side (chunked inference below), about the TDS
  receptive field.
- **Future context is worth ~4.4 points greedy, ~2.3 with the LM.** Same front end, same 5.1 s chunks:
  CNN+uni-LSTM 18.80 / 10.87 vs. CNN+biLSTM 14.40 / 8.60 (LM on whole sessions; chunking does not change
  its greedy CER). Not a capacity effect: the param-matched uni-LSTM (h448,
  6.98 M) is no better (18.35 / 11.56). The LM recovers part of the gap, i.e. part of what the backward pass
  supplies is linguistic. Even causal, the recurrent model beats the (also causal) TDS by 3 points greedy and LM.
- **40 → 100 epochs.** Every model gains 3–8 points; the cosine schedule's final annealing explains only ~0.5 of
  them, the rest is the longer schedule. The ranking of the two stride-4 hybrids flips (CNN+Transformer wins on
  all 3 seeds).

**Chunked inference** (`scripts/chunked_eval.py`): the CNN+biLSTM s4 100-epoch checkpoints, encoder applied at
test time in overlapping chunks (chunk : context per side, in 31.25 Hz frames), greedy test CER:

| chunk : context | chunk length | context per side | test CER (3 seeds) | test DER (seed 1501) |
|---|---|---|---|---|
| whole session (default) | – | – | 14.49 ± 0.51 | 2.7 |
| 160 : 30 (the Transformer's setting) | 5.1 s | 0.96 s | 14.40 ± 0.72 | 2.6 |
| 80 : 15 | 2.6 s | 0.48 s | 32.25 ± 0.48 | 23.3 |
| 40 : 8 | 1.3 s | 0.26 s | 79.58 ± 1.52 | 78.8 |
| 80 : 30 (seed 1501) | 2.6 s | 0.96 s | 14.48 | 2.7 |
| 160 : 8 (seed 1501) | 5.1 s | 0.26 s | 24.88 | 15.0 |

Context per side, not chunk length, is what matters: ~1 s each side recovers whole-session accuracy, and less
context fails almost purely by deletions. So the CNN+Transformer (5.1 s chunks) vs. CNN+biLSTM (whole session)
comparison above is not confounded by the different test protocols.

**The causal LSTM does not generalise to sequences longer than its training windows** (4 s). Greedy test CER /
DER vs. chunk length (context 30 frames ≈ 1 s; seed 1501):

| chunk length | 5.1 s | 10.2 s | 20.5 s | 80 s | whole session |
|---|---|---|---|---|---|
| CNN+uni-LSTM h256 | 18.80 / 4.6 | 19.58 / 6.1 | 20.04 / 7.9 | 20.96 / 9.3 | 21.20 / 9.6 |
| CNN+uni-LSTM h448 | 18.35 / 3.6 | 34.58 / 24.9 | 45.08 / 38.1 | 52.15 / 47.1 | 53.97 / 49.6 |

Its windowed val CER is normal (17.21), but on longer inputs the larger model stops emitting characters (DER
→ 50); the smaller one degrades slowly. The biLSTM shows no drift (whole session 14.49 vs. 14.40 in 5.1 s chunks).
Resetting the state every few seconds (chunking) fixes it at no accuracy cost; training on longer windows would be
the alternative. Whole-session numbers for the causal models: h256 21.20 / 11.65, h448 53.97 / 18.26 (`results.csv`).

40 epochs, seed 1501 (all models):

| Model | greedy | beam+LM (default 2, 2) | params (M) | MFLOPs / s EMG | test-time context |
|---|---|---|---|---|---|
| CNN+biLSTM s4 + grad clipping (**anchor**) | **15.69** | | 6.92 | 710 | whole session |
| CNN+biLSTM, stride 4 | 17.70 | 7.91 | 6.92 | 710 | whole session |
| CNN+biLSTM, stride 2 | 20.73 | 10.22 | 6.92 | 1116 | whole session |
| CNN+Transformer, stride 4 | 21.55 | 10.37 | 6.40 | 792 | 5.1 s chunk |
| biLSTM | 22.33 | 11.71 | 4.56 | 1339 | whole session |
| TDS (baseline) | 24.18 | 10.76 | 5.29 | 1981 | past 1 s |
| GRU (bi) | 25.68 | 12.08 | 3.64 | 1110 | whole session |
| CNN+uni-LSTM, stride 4 | 26.15 | | 4.62 | 567 | past only |
| uni-LSTM (param-matched) | 27.06 | 15.17 | 4.62 | 1355 | past only |
| CNN+uni-LSTM, stride 2 | 30.56 | 18.52 | 4.62 | 829 | past only |

40 epochs is far from converged (see above). Rows here use the default test protocol (uni-LSTMs: whole session).

### RQ2 — Trainability

Vanilla RNN, gradient-norm clipping (1.0) × stride-4 conv downsampling (40 epochs):

| | no downsampling | stride 4 |
|---|---|---|
| no clipping | 79.57 | 24.72 |
| clipping | 42.70 | **20.92** |

Shorter sequences do most of the work; clipping helps on top. `figures/rnn_trainability.pdf`: the pre-clipping
gradient norm is ~500 in the first ~100 steps for all four runs, then ~3–10. Unclipped, those first updates
leave the RNN on an all-blank plateau until epoch ~17 (val CER 100); with clipping it starts learning at epoch ~8. Clipping also helps the gated anchor
(CNN+biLSTM s4: 17.70 → 15.69). Transformer without downsampling: 70.63 at 40 epochs (mostly blanks) but
17.87 at 100 epochs, i.e. slow convergence rather than an architectural failure.

### RQ3 — Temporal resolution of the sequence model

The strided conv sets the encoder's frame rate (125 Hz / stride); the input is still full-band 2 kHz EMG.
Not the same as RQ4, which changes the input itself at a fixed 125 Hz frame rate. 40 epochs.

| stride (frame rate) | 1 (125 Hz) | 2 (62.5) | 4 (31.25) | 8 (15.6) | 16 (7.8) |
|---|---|---|---|---|---|
| CNN+biLSTM, kernel 4 | 25.29 | 20.73 | 17.70 | — | — |
| CNN+biLSTM, kernel = stride | | | 17.70 | 17.09 | 21.35 |
| CNN+biLSTM, kernel 8 | | | 18.13 | 17.09 | |
| CNN+Transformer (kernel 4; = stride at 8) | 70.63 (no conv) | 28.85 | 21.55 | 19.19 | |

Kernel size barely matters (stride 4: 17.70 with kernel 4 vs 18.13 with kernel 8); performance is flat from
31 to 15.6 Hz and breaks at 7.8 Hz. CTC is still feasible at stride 16 (≤33 labels per 4 s window; the
tightest window has 6 spare frames). Conv params grow with the kernel (6.9 / 9.3 / 14.0 M for kernel 4 / 8 / 16).

### RQ4–6 — Direction branches

**Base for all three: the anchor** = CNN+biLSTM stride 4 + gradient clipping, nothing else changed unless the
sweep requires it:
- branch from tag `anchor`; `model=cnn_lstm_ctc module.conv_stride=4 +trainer.gradient_clip_val=1.0`
  (kernel 4, bidirectional)
- 40 epochs, seed 1501; add seeds 1502/1503 at the key points of the curve
- reference point = the existing anchor run (val 14.53 / test 15.69); rerun it only if your change touches the
  default path
- report greedy val/test CER + IER/DER/SER; beam+LM only at the two endpoints, with
  `tune_lm.py --fixed 2 2` (tuned for CNN+biLSTM s4)
- log to `results/<direction>.csv` (same columns as `results.csv`)

| RQ | Sweep | Keep fixed / watch out |
|---|---|---|
| 4 Sampling rate | 2000 (ref) / 1000 / 500 / 250 Hz: anti-alias resample after temporal jitter, before LogSpectrogram | 125 Hz frames and 32 ms windows: `hop_length = fs/125`, `n_fft = 64·fs/2000`, `in_features = (n_fft/2+1)·16`; scale SpecAugment `freq_mask_param` with the bin count (4/2/1/1) |
| 5 Channels | (a) one hand: `to_tensor.fields=[emg_left]` or `[emg_right]`, `module.num_bands=1`, no temporal jitter; errors split by keyboard half. (b) both hands, 16/8/4/2 evenly spaced electrodes per band: `+module.electrode_channels=k`, `in_features = 33k` | select electrodes **after** band rotation |
| 6 Data | 1 / 2 / 4 / 8 / 16 (ref) train sessions, nested subsets | match total steps: scale `max_epochs`, `lr_scheduler.scheduler.warmup_epochs`, `trainer.check_val_every_n_epoch` by (all train windows / subset windows); 2–3 different subsets at 1–2 sessions |

### RQ4 — Sampling rate (`exp/sampling-rate`)

The anchor is trained on the raw 2 kHz EMG resampled to 1000, 500 and 250 Hz, with seeds 1501, 1502 and 1503 at each
rate. Windows stay at 32 ms and frames at 125 Hz, so a lower rate only removes the upper frequency bins. SpecAugment
frequency masking is off here, because its width rounds down to zero at 500 and 250 Hz and would only affect the two
higher rates. With the default masking the 2000 Hz model is the anchor of RQ5 and RQ6 (test 15.53 ± 0.16 greedy).

CER %, mean ± std over the three seeds. LM is beam search with the 6-gram model at the anchor's fixed (2, 2).

| fs (Hz) | val greedy | test greedy | val LM | test LM | params (M) | MFLOPs / s |
|---|---|---|---|---|---|---|
| 2000 | 13.98 ± 0.31 | 15.39 ± 0.21 | 7.39 ± 0.15 | 8.85 ± 0.17 | 6.92 | 710 |
| 1000 | 13.52 ± 0.29 | 14.64 ± 0.72 | 7.23 ± 0.21 | 7.82 ± 0.52 | 6.72 | 562 |
| 500 | 13.81 ± 0.46 | 14.89 ± 0.30 | 7.46 ± 0.41 | 7.46 ± 0.44 | 6.62 | 488 |
| 250 | 16.88 ± 0.53 | 16.54 ± 0.33 | 9.20 ± 0.34 | 9.04 ± 0.31 | 6.57 | 452 |

![RQ4: CER and EMG power against frequency](figures/sampling_rate.png)

A sampling rate of 500 Hz is enough for this model. It is as accurate as 2000 Hz in both sessions and needs 31 % fewer
operations. The 500 Hz model is 1.4 points better on test with the LM, but the validation session shows no
such gain, so we only conclude that nothing is lost.

At 250 Hz accuracy drops. The error is 1.6 to 3.1 points higher than at 500 Hz in every column of the table. Compared
with 2000 Hz it is 2.9 points higher on validation and 1.2 on test with greedy decoding. With the LM the gap stays on
validation (1.8 points) but almost vanishes on test (0.2).

The EMG spectrum fits this picture (figure b). 92 % of the signal power lies below 250 Hz, which is what 500 Hz sampling
can keep, but only 69 % lies below 125 Hz. The errors also change in kind. Compared with 2000 Hz, the 250 Hz model makes
1.4 more substitutions per 100 characters on test and does not miss more keys. Three quarters of these extra
substitutions are between keys typed by the same finger. The model still notices that a key was pressed, but it is worse
at telling apart the keys of one finger.

These results come from one subject with one validation and one test session, and 40 epochs do not bring the anchor to
full convergence. The low rates are simulated by filtering 2 kHz recordings, so a sensor that samples at 500 Hz could
behave differently. The power share also does not show how much each band contributes to decoding.

Runs: `results/sampling-rate.csv`. Commands and configs: `scripts/rq4/README.md`.

### RQ5 — How many electrodes, and which hand? (`exp/channels`)

Anchor, 40 epochs. Test CER %. Greedy = mean ± sample std (ddof = 1) over seeds where several were run:
**3 seeds** (1501/1502/1503) for 16/band, 4/band (0, 4, 8, 12), 2/band (0, 8), left wrist, right wrist; **2 seeds**
(1501/1502) for the pairs (4, 12) and (5, 13); **every other row is seed 1501 only**, including 8/band, all
contiguous/shifted/no-rotation controls, all 1/band electrodes and **all beam+LM numbers** (`tune_lm.py --fixed 2 2`, whole
sessions). Seed std is ≤ 0.54 on test (≤ 0.76 on val); test-session sampling noise alone is ≈ 0.6 points at
CER 20 % (binomial, 4627 keys), so differences of about a point are not resolved. "Key hand" columns: greedy test
CER on the keys typed by that hand (touch-typing assignment; Space separate), from `scripts/channel_analysis.py`;
per-hand substitution/deletion/insertion counts for every run are in `results/channel_analysis/`.
**Selection:** wherever a "best" placement is named it was chosen on val CER (greedy, best checkpoint, 4 s
windows as logged in training), comparing seed-1501 values so that every candidate has the same seed count, and
its test CER is reported. One disclosure: the first six 1/band electrodes (0, 4, 5, 8, 12, 13) were chosen *after*
the 2/band pair results, val and test, were known (members of the best pairs plus 0/8); the other ten were run
afterwards so that all 16 are covered, and the 1/band pick is made on val among all 16.
All runs: `results/channels.csv`; figures: `figures/channels.pdf`, `figures/channels_pairs.pdf`; tables:
`python scripts/plot_channels.py --table`.

| setting | electrodes | params (M) | seeds | test greedy | test beam+LM | left-hand keys | right-hand keys | space |
|---|---|---|---|---|---|---|---|---|
| both wrists, 16/band (= anchor) | 32 | 6.92 | 3 | **15.53 ± 0.16** | **8.11** | 16.0 | 18.1 | 3.6 |
| both wrists, 8/band (0, 2, …, 14) | 16 | 6.72 | 1 | 16.79 | 9.14 | 17.0 | 19.5 | 5.5 |
| both wrists, 4/band (0, 4, 8, 12) | 8 | 6.61 | 3 | 19.91 ± 0.23 | 10.57 | 20.5 | 22.9 | 6.0 |
| both wrists, 2/band (0, 8) | 4 | 6.56 | 3 | 38.07 ± 0.41 | 30.52 | 44.3 | 37.3 | 11.8 |
| both wrists, 2/band, pair chosen on val (5, 13) | 4 | 6.56 | 2 | 22.45 ± 0.35 | – | 25.1 | 23.9 | 5.1 |
| both wrists, 1/band (0) | 2 | 6.54 | 1 | 49.86 | 45.15 | 53.4 | 53.4 | 20.1 |
| both wrists, 1/band, electrode chosen on val (5) | 2 | 6.54 | 1 | 32.12 | – | 36.4 | 33.1 | 8.5 |
| right wrist only, 16 | 16 | 5.54 | 3 | 44.88 ± 0.12 | 40.44 | 72.5 | 20.8 | 7.5 |
| left wrist only, 16 | 16 | 5.54 | 3 | 48.88 ± 0.54 | 43.83 | 23.3 | 80.9 | 47.4 |

The 16/band runs reproduce the anchor's val/test CER exactly (seed 1501: 14.53 / 15.69; the anchor run also
tracked gradient norms, which does not change training): electrode selection is the identity at 16, so the
default path is unchanged.

**Which hand: both, and they are not interchangeable.**
- At a fixed budget of 16 electrodes, 8 per wrist (16.8) beats 16 on one wrist (44.9 right / 48.9 left) by
  28–32 points. One full wrist is worse even than 2 electrodes on each wrist placed badly (38.1 at 0, 8).
- Split by key, each wrist decodes its own hand's keys much better than the other hand's (left wrist: 23.3 on
  left-hand keys vs 80.9 on right-hand keys; right wrist: 20.8 vs 72.5), though still 3–7 points worse than with
  both wrists (16.0 / 18.1). On the other hand's keys the errors are largely deletions (seed 1501: 66 % of them for
  the left wrist, 46 % for the right; counts in `results/channel_analysis/`). Parameter count does not explain the
  gap: the both-wrist 1/band models have more parameters (6.54 M vs 5.54 M) and range from 32 to 56 depending
  on the electrode.
- **Space is decoded mainly from the right wrist** (7.5 with the right wrist alone vs 47.4 with the left);
  apparently this subject usually hits Space with the right thumb. The right wrist's 4-point advantage comes
  entirely from Space: on all other keys the two wrists make the same number of errors (seed means: right 2040 vs
  left 2028; Space accounts for 0.8 vs 5.1 CER points).
- LM gains (greedy → beam+LM, seed 1501): 16/band −7.6, 8/band −7.7, 4/band −9.5, 2/band (0, 8) −7.2,
  1/band (0) −4.7, right wrist −4.5, left wrist −5.6. The gain depends on the starting CER; at similar greedy CER the left wrist
  (49.4 → 43.8, −5.6) and the both-wrist 1/band (0) model (49.9 → 45.1, −4.7) gain about the same, so these
  numbers do not show a specific limitation of the LM for one wrist.

**How many electrodes: 4–8 per wrist lose little; at 1–2 per wrist the answer depends on placement.**
- From 16 down to 4 per band CER degrades gracefully (seed 1501, greedy / LM): 16 → 8 per band +1.1 / +1.0,
  8 → 4 +3.3 / +1.4. With the LM, 4 evenly spaced electrodes per wrist (8 in total) reach 10.6 vs 8.1 with all 32
  (single seed). The two evenly spaced 4/band subsets we tested agree (0, 4, 8, 12: 19.91 ± 0.23;
  2, 6, 10, 14: 19.84). Both contiguous blocks of 4 we tested (single seed) are worse than the spread subsets, and
  their placement matters too: block 0–3 (a weak region) 27.94, block 4–7 (the best region) 24.08, vs 19.8–19.9 spread out. So even on the
  best electrodes, four adjacent ones lose ~4 points to four spread around the wrist. (At 2/band the comparison
  depends on placement: the adjacent pair (0, 1) = 34.36 beats the spread pair (0, 8) = 38.07, but the adjacent
  pairs (4, 5) = 28.83 / (5, 6) = 28.57 lose to the spread pairs (4, 12) = 23.11 / (5, 13) = 22.45.)
- **Below 4 per band the curve is not a property of the count alone** (`figures/channels.pdf` (a): grey bars =
  range over placements). The "evenly spaced from electrode 0" line (38.1 at 2/band, 49.9 at 1/band) happens to
  use poor electrodes; across placements, 2/band ranges 22.4–38.1 (all 8 pairs) and 1/band 32.1–55.5 (all 16
  electrodes). The drop from 4 to 1–2 electrodes per band should be quoted as a range, not one number.

2 electrodes per band, evenly spaced pair (i, i+8), the same pair on both wrists (`figures/channels_pairs.pdf`):

| electrodes | 0, 8 | 1, 9 | 2, 10 | 3, 11 | 4, 12 | **5, 13** | 6, 14 | 7, 15 |
|---|---|---|---|---|---|---|---|---|
| val | 37.25 ± 0.29 | 32.81 | 28.11 | 24.90 | 23.77 ± 0.06 | **22.55 ± 0.06** | 25.65 | 34.23 |
| test | 38.07 ± 0.41 | 32.72 | 27.88 | 25.39 | 23.11 ± 0.38 | **22.45 ± 0.35** | 26.43 | 33.63 |
| seeds | 3 | 1 | 1 | 1 | 2 | 2 | 1 | 1 |

A contiguous pair (0, 1) gives 34.36. 1 electrode per band, the same index on both wrists (seed 1501):

| electrode | 0 | 1 | 2 | 3 | 4 | **5** | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val | 48.40 | 43.60 | 37.37 | 34.82 | 32.54 | **30.44** | 34.80 | 42.78 | 47.72 | 47.83 | 46.23 | 48.07 | 49.49 | 47.05 | 48.40 | 52.84 |
| test | 49.86 | 44.50 | 40.91 | 38.02 | 33.30 | **32.12** | 37.69 | 44.54 | 46.40 | 48.11 | 48.04 | 50.42 | 50.27 | 47.27 | 48.74 | 55.52 |

- CER varies smoothly with the position of the pair around the band: best for pairs around electrodes 4–5
  (+12–13), worst around 0 / 8 and 7 / 15. The val-chosen pair (5, 13) and its neighbour (4, 12) differ by 0.7 on
  test (1.2 on val), comparable to the noise level above, so we read this as "the region around electrodes 4–5", not as
  one optimal pair.
- Single electrodes show the same picture at finer resolution: one optimum at electrodes 4–5 (test 33.3 /
  32.1), falling off smoothly on both sides (3: 38.0, 6: 37.7; 1: 44.5, 7: 44.5), and electrodes 8–15 and 0 all
  poor (46–56). Electrode 5 is the val pick among all 16, the same as among the first six. Because of the ±1
  rotation before selection (Caveats), neighbouring electrodes share training inputs, so this profile has
  ±1-electrode resolution.
- A second electrode on the *opposite* side of the band helps more than an adjacent one, even though it is weak
  on its own (electrodes 12 / 13 alone: 50.3 / 47.3): 4 → (4, 12): 33.3 → 23.1 and 5 → (5, 13): 32.1 → 22.4
  (−10), vs 4 → (4, 5): 33.3 → 28.8 and 5 → (5, 6): 32.1 → 28.6 (−4). The adjacent pairs and single electrodes
  are single-seed, but the ~6-point difference is far above the noise level.

Caveats: 40 epochs (the anchor is not converged; RQ1: 100 epochs → 14.48), single subject, test = one session.
Electrode index i means the same band position on both wrists; whether it covers the same muscle on the left and
right forearm is unknown. **Band rotation (±1 electrode) is applied before the selection**, so e.g. the
"electrode 5" model is trained on electrodes 4, 5 and 6 (a third of the time each) and tested on 5 only. Two
consequences: neighbouring placements are not independent measurements (the placement resolution is ±1
electrode), and the train/test input mismatch grows as k shrinks. A control without rotation
(`band_rotation.transform.offsets=[0]`, settings `…r0`, seed 1501) does not improve the sparse models: electrode 5
val 30.95 / test 33.59 vs 30.44 / 32.12 with rotation; pair (5, 13) val 22.02 / test 23.19 vs 22.51 / 22.20 (same
seed). So the rotation does not appear to inflate the 1–2/band numbers; the ±1 resolution caveat remains.
The rotation-invariant MLP pools over ±1 *index* shifts of the kept electrodes, i.e. over ±16/k physical positions at k electrodes per band. Per-hand
values depend on how Levenshtein breaks ties between equally short alignments (a substitution+insertion can be
charged to either hand); totals do not.

Reproduce (on the VM): `bash scripts/gcp/launch_channels.sh add ch_<setting>_40ep_s<seed> ...` then
`bash scripts/gcp/launch_channels.sh lanes 3`; setting = `both<k>[c][s<start>][r0]` (k electrodes per band,
evenly spaced or contiguous `c`, first electrode `start`, `r0` = no band rotation), `left`, `right`. LM: `bash scripts/gcp/lm_channels.sh <run>...`;
CSV + `results/channel_analysis/`: `python scripts/collect_channels.py`; figures + README tables:
`python scripts/plot_channels.py --table`.

### RQ6 — Data efficiency (`exp/data-efficiency`)

The anchor trained on subsets of the 16 train sessions; val/test unchanged. The 16 sessions come from two
recording blocks 7 weeks apart (10 on 2021-06-02..05, 6 on 07-21..22); val (06-04) and test (06-02) are both
June. Subsets (`scripts/rq6/make_subsets.py`, list in `scripts/rq6/subsets.tsv`):
- **nested curve** 1 ⊂ 2 ⊂ 4 ⊂ 8 ⊂ 16 sessions, stratified to keep the June:July ratio, plus a **second,
  disjoint draw** at 1 and 2 sessions (subset variance);
- **June-6 vs July-6**: six June sessions vs. the six July ones (near to vs. far from the val/test days).

Every run gets the anchor's ~4800 optimizer steps (`max_epochs`, warmup, val interval scaled by the batches per
epoch), seed 1501. Beam+LM at the anchor's fixed (2, 2), whole sessions. Rows: `results/data-efficiency.csv`;
figure `figures/rq6_data_efficiency.{pdf,png}` (`scripts/rq6/plot_rq6.py`).

| train data | min | val greedy | test greedy | val LM | test LM |
|---|---|---|---|---|---|
| 1 session (06-04, val day) | 15 | 35.29 | 47.11 | 30.88 | 43.53 |
| 1 session, 2nd draw (06-03) | 16 | 42.02 | 41.69 | 37.49 | 38.34 |
| 2 sessions | 30 | 28.47 | 34.41 | 21.55 | 29.20 |
| 2 sessions, 2nd draw | 31 | 32.68 | 32.14 | 27.21 | 26.15 |
| 4 sessions | 63 | 24.21 | 27.02 | 16.49 | 20.51 |
| 8 sessions | 128 | 18.30 | 20.21 | 10.57 | 13.94 |
| 16 sessions (anchor) | 256 | 14.53 | 15.69 | 7.93 | 8.11 |
| June-6 | 99 | 22.68 | 22.82 | 14.52 | 16.58 |
| July-6 | 89 | 21.78 | 25.31 | 13.90 | 18.82 |

- **No saturation at 16 sessions.** Test CER falls by a near-constant factor per doubling of data: ×0.77 greedy,
  ×0.67 beam+LM (log-log fit over the nested curve, slopes −0.38 / −0.57). Extrapolating the fit (single seed,
  one subject; indicative only), test LM CER 5 % would need ~11 h of data, ~2.6× the current 4.3 h.
- **The LM's gain grows with data**: 3.6 pts (8 %) at 1 session → 7.6 pts (48 %) at 16. The char LM can only fix a
  hypothesis that is mostly right; with weak emissions it has little to rescore.
- **Small-data models plateau rather than overfit** (figure b): val CER improves only slowly after ~1000 steps at
  1–2 sessions but never turns back up, so the step-matched budget is not what limits them.
- **Which session, not just how many, dominates at 1–2 sessions.** The two 1-session draws differ by 5.4 test
  (greedy) and in opposite directions on val and test: the session recorded on the val day (18 min before the val
  session) is 6.7 better on val and 5.4 worse on test than a 06-03 session, plausibly because sessions on the same
  day share the band placement. At 2 sessions the draws differ by 2.3–3.0 on test.
- **Recording block (June vs. July) shows no consistent effect.** July-6 is better on val (−0.9 greedy / −0.6 LM)
  and worse on test (+2.5 / +2.2), although June-6 contains sessions from both the val and the test day and has
  12 % more data. The difference is within the subset-to-subset spread above. Data from 7 weeks later
  transfers about as well as same-week data, beyond the single-session day effect.
- Caveats: one seed per point (the anchor's seed std is ~0.5 greedy); one subject; the 16-session point is the
  existing anchor run (same recipe and step count, 40 epochs).

## Evaluation protocol

- Splits fixed in `config/user/single_user.yaml` (16 train / 1 val / 1 test session). Select on val, report test.
- Fixed epoch budget, no early stopping (warmup + cosine LR anneals only at the end); the best-val checkpoint is tested.
- Train on 4 s windows; test feeds the whole session (Transformer: overlapping chunks to bound memory).
- Beam+LM: wikitext-103 6-gram char LM. Tune `lm_weight` / `insertion_bonus` with `scripts/tune_lm.py`, which decodes
  the **whole** val session. The built-in `decoder=ctc_beam` eval decodes val in 4 s windows, cutting LM context
  (anchor: val 11.70 windowed vs. 8.13 whole), so it is not used for tuning.

## Setup

**Data** (not in git): subject 89335547 from <https://ucla.box.com/s/3xc4nwpfjfpo6ydjs94t0v2kuq37d5eg>;
unzip so the 18 `.hdf5` files sit directly in `data/`.

**GPU VM on GCP** (own project, billing account "Billing Account for Education"; GPU quota is 1 per project):
```bash
gcloud auth login && gcloud config set project <PROJECT_ID>
bash scripts/gcp/find_gpu_vm.sh               # finds a zone with a free T4/L4 and creates the VM
gcloud config set compute/zone <ZONE> && gcloud compute ssh nndl-vm
# on the VM:
sudo apt-get install -y gh && gh auth login && gh auth setup-git
gh repo clone rhine-yangrui/emg2qwerty-c247 ~/emg2qwerty && cd ~/emg2qwerty
bash scripts/gcp/setup_vm.sh                  # venv + deps + kenlm + sanity check
```
Upload data with `gcloud compute scp 89335547.zip nndl-vm:~/` (~4 h from home) and unzip into `data/`.
Stop the VM when idle (`gcloud compute instances stop nndl-vm`). On `ZONE_RESOURCE_POOL_EXHAUSTED`, snapshot the
disk and recreate: `SNAPSHOT=<snap> VM_NAME=<new> bash scripts/gcp/find_gpu_vm.sh`.

## Run

```bash
python -m emg2qwerty.train user=single_user model=cnn_lstm_ctc module.conv_stride=4 +trainer.gradient_clip_val=1.0 trainer.max_epochs=40  # anchor
python scripts/tune_lm.py /abs/path/epoch=XX.ckpt cnn_lstm_ctc module.conv_stride=4 [--fixed W B]
python scripts/model_stats.py [model overrides...] [--csv model_stats.csv]
```
Models: `tds_conv_ctc`, `rnn_ctc`, `lstm_ctc`, `gru_ctc`, `lstm_uni_ctc`, `cnn_lstm_ctc`, `transformer_ctc`,
`cnn_transformer_ctc`. Outputs go to `logs/` (git-ignored); run long jobs in `tmux`.
RQ1–3 runs: `scripts/gcp/launch_phase1.sh`; their LM tuning: `scripts/gcp/phase1_lm.sh`.

## Code

| File | Contents |
|---|---|
| `emg2qwerty/lightning.py` | data module; `TDSConvCTCModule`, `RNNCTCModule`, `TransformerCTCModule`, `CNNTDSCTCModule` (all take `num_bands` / `electrode_channels`) |
| `emg2qwerty/modules.py` | `TDSConvEncoder`, `RNNEncoder`, `TransformerEncoder`, `TemporalConvDownsample`, `chunked_forward`, front-end blocks |
| `emg2qwerty/transforms.py` | log-spectrogram + augmentations; `SelectElectrodes` (RQ5 electrode subsets) |
| `config/model/*.yaml` | one file per model |
| `scripts/` | `model_stats.py`, `tune_lm.py`, `chunked_eval.py`, `export_curves.py`, `channel_analysis.py` / `collect_channels.py` / `plot_channels.py` (RQ5), `gcp/` (VM creation, setup, phase-1 and RQ5 launchers) |
| `figures/` | training curves (`curves.csv`) and report figures, from `scripts/export_curves.py` |
| `scripts/rq4/` | RQ4: `run_rq4.sh` (train / LM at 2000/1000/500/250 Hz), `analyze_rq4.py` (spectra, confusions), `plot_rq4.py`; resampling in `emg2qwerty/resample.py`, configs `config/transforms/log_spectrogram_fs*.yaml` |
| `scripts/rq6/` | RQ6: `make_subsets.py` (subset configs `config/user/rq6_*.yaml` + `subsets.tsv`), `run_rq6.sh` (train / LM / summary on one VM), `plot_rq6.py` |
| `results/` | per-direction results (`sampling-rate.csv`, `channels.csv`, `data-efficiency.csv`), same columns as `results.csv` |
| `report/` | final report (NeurIPS 2024 LaTeX: `main.tex`, `references.bib`, `figures/`) |

A model that downsamples in time must override `emission_lengths()` (see `RNNCTCModule`).

## Team rules

- `main` always runs; develop on a branch. Never commit data / checkpoints / logs.
- Change one thing at a time. Log every finished run (commit, seed, `params_M`, `MFLOPs_per_s`).

## Citation

```
@misc{sivakumar2024emg2qwerty,
  title={emg2qwerty: A Large Dataset with Baselines for Touch Typing using Surface Electromyography},
  author={Sivakumar, Viswanath and Seely, Jeffrey and Du, Alan and Bittner, Sean R and Berenzweig, Adam and Bolarinwa, Anuoluwapo and Gramfort, Alexandre and Mandel, Michael I},
  year={2024}, eprint={2410.20081}, archivePrefix={arXiv}, primaryClass={cs.LG}
}
```
