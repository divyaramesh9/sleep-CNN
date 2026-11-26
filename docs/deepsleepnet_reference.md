# DeepSleepNet reference notes (for later model work — not Part 1 code)

Sources verified 2026-11-26:

- Paper: Supratak et al., *DeepSleepNet: a Model for Automatic Sleep Stage
  Scoring based on Raw Single-Channel EEG*, arXiv:1703.04046
- Reference code: https://github.com/akaraspt/deepsleepnet, inspected at
  commit `eb72f9b27af54e6caa1f1bd89a285c58ebfe7779` (HEAD, 2024-07-19)
- Dataset: https://physionet.org/content/sleep-edfx/1.0.0/

## Verified paper / reference-code settings

| Setting | Value | Where verified |
|---|---|---|
| Optimizer | Adam, beta1=0.9, beta2=0.999 | `deepsleep/optimize.py` |
| CNN pretraining LR / batch / epochs | 1e-4 / 100 / 100 | `trainer.py` `adam(lr=1e-4)`, `train.py` `batch_size=100`, `batch_train.sh` `--pretrain_epochs=100` |
| Fine-tuning LRs | CNN vars 1e-6, sequence/classifier vars 1e-4 | `trainer.py` `adam_clipping_list_lr(list_lrs=[1e-6, 1e-4])` |
| Sequence batch size / seq length / epochs | 10 / 25 / 200 | `train.py` (`batch_size=10, seq_length=25`), `--finetune_epochs=200` |
| Gradient clipping | global-norm, threshold 10.0 | `optimize.py` `clip_by_global_norm(clip_value=10.0)` (applied at fine-tune only) |
| Recurrent stack | 2 bidirectional LSTM layers, 512 units per direction (1024-dim output) | `model.py` `n_rnn_layers=2`, `hidden_size = 512` |
| Ordinary dropout | keep_prob 0.5 → drop prob 0.5 (feature + sequence) | `model.py` `tf.nn.dropout(keep_prob=0.5)` |
| L2 regularization | wd=1e-3 on the FIRST conv of each CNN branch only | `model.py` `_conv1d_layer(..., wd=1e-3)` |
| Batch norm | epsilon 1e-5, moving-average decay 0.999 | `nn.py` `batch_norm(decay=0.999, epsilon=1e-5)` |

Reference preprocessing notes (their `prepare_physionet.py`):

- Channel `EEG Fpz-Cz`, 30 s epochs, labels W/1/2/{3,4}/R = 0–4.
- They pair PSG/hypnogram by *sorted list position* and assert equal
  `startdate`; they delete movement/unknown samples, which SPLICES
  non-adjacent epochs together. Our pipeline instead pairs by recording id,
  keeps original indices, and marks exclusions as gaps (block ids).
- Their `download_physionet.sh` wgets a hard-coded file list (older
  20-subject-era usage incl. `.hyp` files). We did NOT copy it; our
  inventory is generated from the live listing + SHA256SUMS.
- Their split is per-subject k-fold over the 20-subject subset
  (`n_folds`, `fold_idx` in `train.py`), not our fixed 62/8/8 split.

## Our adaptations (differences — do not claim exact reproduction)

- **Unidirectional LSTM**: our CNN–LSTM variants are adaptations; the paper
  uses BiLSTM only.
- **Context windows**: ours are the bounded windows in
  `configs/preprocess_config.yaml` (radius 0/1/3/5 around or before the
  target), NOT the paper's 25-epoch training sequence. A 25-epoch training
  chunk alone does not establish a strict 25-epoch effective-context limit.
- **Split**: fixed subject-grouped 80/10/10 (62/8/8, seed 42) vs the
  paper's subject k-fold.
- **Validation**: we hold out validation subjects for model selection; test
  subjects are reserved for final evaluation.
- **Dropout**: ordinary dropout (p=0.5) is a different mechanism from our
  planned whole-neighbor-embedding dropout; the sweep applies only to the
  four contextual LSTM/BiLSTM configs, not baseline or neighbors-only.
- **Normalization**: we store calibrated µV amplitudes with no dataset-
  wide fitted statistics; any learned normalization must be fit on train
  subjects only.
- **Data scope**: full 153-recording Sleep Cassette (~78 subjects), not
  the older 20-subject subset.
