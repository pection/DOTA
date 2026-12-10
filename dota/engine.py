"""Shared helpers for train.py, evaluate.py and predict.py."""

import math

import torch

from .metrics import score_predictions
from .retrieval import retrieval_augmented_decode


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def run_evaluation(model, loader, device, retriever=None, rag_k=10, rag_margin=math.inf):
    """Accuracy, NED and (when every label is encodable) mean loss over a loader.

    Returns a dict with accuracy, ned, count, loss (or None), and the lists
    predictions and labels.
    """
    model.eval()
    predictions, labels = [], []
    loss_sum, loss_count = 0.0, 0
    for images, batch_labels, targets in loader:
        images = images.to(device)
        emissions = model(images).float()
        ids = model.decode_ids(emissions)
        preds = model.tokenizer.decode_batch(ids)
        if retriever is not None:
            preds = retrieval_augmented_decode(
                model, emissions, preds, retriever, k=rag_k, margin=rag_margin
            )
        if targets is not None:
            loss_sum += model.loss(emissions, targets.to(device)).item() * len(batch_labels)
            loss_count += len(batch_labels)
        predictions.extend(preds)
        labels.extend(batch_labels)
    result = score_predictions(predictions, labels, model.tokenizer)
    result["loss"] = loss_sum / loss_count if loss_count == len(labels) and loss_count else None
    result["predictions"], result["labels"] = predictions, labels
    return result
