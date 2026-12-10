"""Collect predictions and compute comparable sleep stage metrics."""

import numpy as np
import torch

from .data_loading import STABILITY_NAMES, STAGE_NAMES


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    actual, predicted, stability = [], [], []
    for x, y, flags in loader:
        x = x.to(device)
        actual.append(y.numpy())
        predicted.append(model(x).argmax(dim=1).cpu().numpy())
        stability.append(flags.numpy())
    return np.concatenate(actual), np.concatenate(predicted), np.concatenate(stability)


def scores(actual, predicted):
    n_classes = len(STAGE_NAMES)
    confusion = np.bincount(
        n_classes * actual + predicted, minlength=n_classes**2
    ).reshape(n_classes, n_classes)
    support = confusion.sum(axis=1)
    true_positives = confusion.diagonal()
    denominator = support + confusion.sum(axis=0)
    f1 = np.divide(
        2.0 * true_positives, denominator,
        out=np.zeros(n_classes), where=denominator > 0,
    )
    recall = np.divide(
        true_positives, support, out=np.zeros(n_classes), where=support > 0
    )
    return {
        "n_epochs": int(len(actual)),
        "accuracy": float(true_positives.sum() / len(actual)),
        "macro_f1": float(f1.mean()),
        "support": support.tolist(),
        "recall": recall.tolist(),
        "confusion_matrix": confusion.tolist(),
    }



def scores_by_stability(actual, predicted, stability):
    groups = {}
    for flag, name in STABILITY_NAMES.items():
        mask = stability == flag
        if mask.any():
            groups[name] = scores(actual[mask], predicted[mask])
    return groups


def print_validation(final_epoch, overall, groups):
    print(f"Final epoch: {final_epoch} | Overall validation macro-F1: {overall['macro_f1']:.3f}")
    for name in STABILITY_NAMES.values():
        if name in groups:
            result = groups[name]
            print(f"{name}: n={result['n_epochs']:,}, macro-F1={result['macro_f1']:.3f}")
        else:
            print(f"{name}: n=0")
    for stage, name in STAGE_NAMES.items():
        count = overall["support"][stage]
        recall = f"{overall['recall'][stage]:.3f}" if count else "undefined"
        print(f"{name}: recall={recall}, n={count:,}")
    print(np.asarray(overall["confusion_matrix"]))
