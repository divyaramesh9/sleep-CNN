"""Validation early stopping for runs that checkpoint every fifth epoch."""

from pathlib import Path
from statistics import mean

from .paths import resolve_saved_path


class EarlyStopping:
    block_size = 5
    min_delta = 0.005
    patience = 2

    def __init__(self, enabled, history, resume=None, saved_selection=None):
        self.enabled = enabled
        self.best_mean = None
        self.best_epoch = None
        self.best_path = None
        self.stale_blocks = 0
        self.should_stop = False
        if enabled:
            for end in range(self.block_size, len(history) + 1, self.block_size):
                path = Path(resume)
                if end != len(history):
                    path = path.with_name(f"epoch_{end:03d}.pt")
                self.observe(history[:end], path, verbose=False)
                if self.should_stop:
                    break
            if saved_selection and saved_selection["epoch"] == self.best_epoch:
                # This can point to an earlier run when resuming across several folders.
                if not self.best_path.is_file():
                    saved_path = Path(saved_selection["path"])
                    if "model_runs" in Path(resume).parts:
                        checkpoint = Path(resume)
                        runs = Path(*checkpoint.parts[:checkpoint.parts.index("model_runs") + 1])
                        saved_path = resolve_saved_path(saved_path, runs)
                    self.best_path = saved_path

    def observe(self, history, path, *, verbose=True):
        if not self.enabled or self.should_stop or len(history) % self.block_size:
            return
        batch = history[-self.block_size:]
        block_mean = mean(row["validation"]["macro_f1"] for row in batch)
        if self.best_mean is None or block_mean - self.best_mean >= self.min_delta - 1e-12:
            self.best_mean = block_mean
            self.best_epoch = batch[-1]["epoch"]
            self.best_path = path
            self.stale_blocks = 0
        else:
            self.stale_blocks += 1
        self.should_stop = self.stale_blocks >= self.patience
        if verbose:
            print(f"Epochs {batch[0]['epoch']}–{batch[-1]['epoch']} | "
                  f"mean val macro-F1 {block_mean:.4f} | "
                  f"blocks without improvement {self.stale_blocks}/{self.patience}",
                  flush=True)

    def selection(self):
        if self.best_epoch is not None:
            return {"epoch": self.best_epoch, "path": str(self.best_path.resolve())}
        return None

    def restore(self, model, completed_epoch):
        if self.best_epoch is None:
            return completed_epoch
        if self.best_epoch != completed_epoch:
            import torch

            if not self.best_path.is_file():
                raise FileNotFoundError(
                    f"Selected epoch {self.best_epoch} is missing at {self.best_path}. "
                    "Keep the earlier progress folders when resuming, or set EARLY_STOPPING "
                    "to False to evaluate or continue with the specified checkpoint."
                )
            checkpoint = torch.load(self.best_path, map_location="cpu", weights_only=True)
            if checkpoint["epoch"] != self.best_epoch:
                raise ValueError(f"Unexpected epoch in selected checkpoint {self.best_path}.")
            model.load_state_dict(checkpoint["state_dict"])
        reason = "Early stopping" if self.should_stop else "Epoch limit reached"
        print(f"{reason} after epoch {completed_epoch}. Using epoch {self.best_epoch} "
              f"(block mean macro-F1 {self.best_mean:.4f}): {self.best_path}", flush=True)
        return self.best_epoch
