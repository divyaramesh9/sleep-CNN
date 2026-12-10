"""Bounded recurrent models for the project's Sleep-EDF split."""
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data_loading import STAGE_NAMES
from .paths import resume_settings_match
from .early_stopping import EarlyStopping
from .metrics import scores
from .models.encoder import DeepSleepNetEncoder


def bounds(record, direction, length):
    radius = {"neighbors": 1, "short": 5, "long": 12}[length]
    if direction not in ("past_only", "bidirectional"):
        raise ValueError("Unknown context direction.")
    future = radius if direction == "bidirectional" else 0
    n = len(record.labels)
    breaks = (np.diff(record.orig_epoch_idx) != 1) | (np.diff(record.block_id) != 0)
    edges = np.r_[0, np.flatnonzero(breaks) + 1, n]
    for left, right in zip(edges[:-1], edges[1:]):
        for target in range(left, right):
            yield max(left, target - radius), min(right, target + future + 1), target


class Windows(torch.utils.data.Dataset):
    def __init__(self, records, direction, length):
        self.records = records
        self.index = [
            (i, start, stop, target)
            for i, record in enumerate(records)
            for start, stop, target in bounds(record, direction, length)
        ]
        if not self.index:
            raise ValueError("No retained targets.")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        recording, start, stop, target = self.index[i]
        rec = self.records[recording]
        x = torch.from_numpy(rec.eeg[start:stop, None, :])
        return x, target - start, int(rec.labels[target]), int(rec.stability[target])


def collate(batch):
    signals, targets, labels, flags = zip(*batch)
    lengths = [len(x) for x in signals]
    return torch.cat(signals), lengths, torch.tensor(targets), torch.tensor(labels), torch.tensor(flags)


class ContextModel(nn.Module):
    def __init__(self, bidirectional):
        super().__init__()
        self.encoder = DeepSleepNetEncoder()
        width = self.encoder.feature_size
        output = 1024 if bidirectional else 512
        self.recurrent = nn.LSTM(width, 512, num_layers=2, dropout=0.5,
                                 bidirectional=bidirectional, batch_first=True)
        self.projection = nn.Linear(width, output, bias=False)
        self.norm = nn.BatchNorm1d(output, momentum=0.001)
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(output, len(STAGE_NAMES))

    def forward(self, x, lengths, targets):
        # Only real epochs enter the CNN. Packing excludes missing neighbors.
        features = self.encoder(x)
        padded = nn.utils.rnn.pad_sequence(features.split(lengths), batch_first=True)
        packed = pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
        recurrent, _ = self.recurrent(packed)
        sequence, _ = pad_packed_sequence(recurrent, batch_first=True)
        rows = torch.arange(len(lengths), device=x.device)
        targets = targets.to(x.device)
        shortcut = self.projection(padded[rows, targets])
        if self.training and len(lengths) == 1:
            shortcut = nn.functional.batch_norm(
                shortcut, self.norm.running_mean, self.norm.running_var,
                self.norm.weight, self.norm.bias, training=False, eps=self.norm.eps
            )
        else:
            shortcut = self.norm(shortcut)
        combined = self.dropout(sequence[rows, targets]) + torch.relu(shortcut)
        return self.classifier(self.dropout(combined))


@torch.inference_mode()
def predict_context(model, loader, device):
    model.eval()
    actual, predicted, flags = [], [], []
    for x, lengths, target, y, stability in loader:
        logits = model(x.to(device), lengths, target)
        actual.append(y.numpy())
        predicted.append(logits.argmax(1).cpu().numpy())
        flags.append(stability.numpy())
    return tuple(np.concatenate(v) for v in (actual, predicted, flags))


def initialize_encoder(model, path, split_hash):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    previous = saved.get("settings", {}).get("split_hash")
    if previous and previous != split_hash:
        raise ValueError("CNN checkpoint uses a different split manifest.")
    weights = saved.get("state_dict", saved)
    model.encoder.load_state_dict({
        key.removeprefix("encoder."): value for key, value in weights.items()
        if key.startswith("encoder.")
    })
    print("Loaded CNN encoder, training epoch:", saved.get("epoch", saved.get("final_epoch", "unknown")))


def fit_context(model, train, val, device, settings, total, root, resume=None, *,
                early_stopping=False):
    if total < 1:
        raise ValueError("Choose at least one training pass.")
    head = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.Adam([
        {"params": model.encoder.parameters(), "lr": settings["encoder_lr"]},
        {"params": head, "lr": settings["head_lr"]},
    ])
    history = []
    saved_selection = None
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if not resume_settings_match(saved["settings"], settings, root.parent):
            raise ValueError("Restore the original run settings, including the CNN path.")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        saved_selection = saved.get("early_stopping_selection")
        train.generator.set_state(saved["shuffle"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        del saved
    if total < len(history):
        raise ValueError("Target must be at least the completed epoch count.")
    folder = root / ("progress_" + uuid4().hex[:10])
    stopping = EarlyStopping(early_stopping and not settings["smoke"] and len(history) < total,
                             history, resume, saved_selection)
    for epoch in range(len(history) + 1, total + 1):
        if stopping.should_stop:
            break
        model.train()
        loss_sum = 0.0
        for x, lengths, target, y, _ in train:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(device), lengths, target)
            loss = nn.functional.cross_entropy(logits, y.to(device))
            for branch in (model.encoder.small, model.encoder.large):
                loss = loss + 0.5 * settings["first_conv_l2"] * branch.first_conv[1].weight.square().sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(y)
        actual, predicted, _ = predict_context(model, val, device)
        metrics = scores(actual, predicted)
        mean_loss = loss_sum / len(train.dataset)
        history.append(dict(epoch=epoch, train_loss=mean_loss, validation=metrics))
        print(f"{epoch} | loss {mean_loss:.4f} | val accuracy {metrics['accuracy']:.3f} | "
              f"val macro-F1 {metrics['macro_f1']:.3f}", flush=True)
        if not settings["smoke"] and (epoch % stopping.block_size == 0 or epoch == total):
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"epoch_{epoch:03d}.pt"
            stopping.observe(history, path)
            temporary = path.with_suffix(".tmp")
            try:
                torch.save(dict(epoch=epoch, settings=settings, history=history,
                                early_stopping_selection=stopping.selection(),
                                state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                                shuffle=train.generator.get_state(), cpu_rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
                           temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            print("Saved resumable checkpoint:", path, flush=True)
    return stopping.restore(model, len(history)), history
