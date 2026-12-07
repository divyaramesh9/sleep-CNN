"""Train classifiers and monitor validation performance."""

from pathlib import Path
from uuid import uuid4

import torch
from torch import nn

from .early_stopping import EarlyStopping
from .evaluate import predict, scores


def train_one_pass(model, loader, device, optimizer, criterion, l2_weights, first_conv_l2):
    model.train()
    loss_sum = 0.0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        if first_conv_l2:
            loss = loss + 0.5 * first_conv_l2 * sum(w.square().sum() for w in l2_weights)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(y)
    return loss_sum / len(loader.dataset)


def fit(model, train_loader, val_loader, device, *, num_epochs, learning_rate,
        l2_weights=(), first_conv_l2=0.0, folder=None, resume=None, settings=None,
        early_stopping=False):
    if num_epochs < 1:
        raise ValueError("num_epochs must be at least one.")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.999))
    criterion = nn.CrossEntropyLoss()
    history = []
    saved_selection = None
    start = 0
    if resume:
        saved = torch.load(Path(resume), map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise ValueError("Use the same split, seed, batch size and optimizer settings to resume.")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        saved_selection = saved.get("early_stopping_selection")
        start = saved["epoch"]
        if num_epochs < start:
            raise ValueError("Choose a target at least as large as the saved epoch.")
        train_loader.generator.set_state(saved["shuffle"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        print(f"Loaded epoch {start} from {resume}")
        del saved
    stopping = EarlyStopping(early_stopping and folder is not None and start < num_epochs,
                             history, resume, saved_selection)
    for epoch in range(start + 1, num_epochs + 1):
        if stopping.should_stop:
            break
        train_loss = train_one_pass(
            model, train_loader, device, optimizer, criterion, l2_weights, first_conv_l2
        )
        actual, predicted, _ = predict(model, val_loader, device)
        val = scores(actual, predicted)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation": val})
        print(f"{epoch:02d} | train loss {train_loss:.4f} | "
              f"val accuracy {val['accuracy']:.3f} | val macro-F1 {val['macro_f1']:.3f}",
              flush=True)
        if folder is not None and (epoch % stopping.block_size == 0 or epoch == num_epochs):
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"epoch_{epoch:03d}.pt"
            stopping.observe(history, path)
            temporary = folder / f".{uuid4().hex}.tmp"
            try:
                torch.save({
                    "epoch": epoch, "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "history": history,
                    "settings": settings, "early_stopping_selection": stopping.selection(),
                    "shuffle": train_loader.generator.get_state(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                }, temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            print(f"Saved resumable checkpoint: {path}", flush=True)
    return stopping.restore(model, len(history)), history
