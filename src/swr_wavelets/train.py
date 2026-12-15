"""Training and evaluation with train and test sets split by animal."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def pick_device():
    """CUDA when available, else CPU (the original hard-coded CUDA)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_by_animal(animal, test_size=0.25, seed=0):
    """Train and test indices with no animal in both sets.

    Fixed from the original code, which split events at random: windows from
    the same animal ended up in both sets, so the test score measured, in part,
    recognition of the animal rather than of the learning state.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(np.zeros(len(animal)), groups=animal))
    assert not set(animal[train_idx]) & set(animal[test_idx])
    return train_idx, test_idx


def _loader(X, y, batch_size, shuffle, seed=0):
    dataset = TensorDataset(
        torch.as_tensor(X, dtype=torch.float32).unsqueeze(1), torch.as_tensor(y, dtype=torch.long)
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None)


@torch.no_grad()
def predict(model, X, batch_size=512, device=None):
    """Predicted class of each window."""
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for xb, _ in _loader(X, np.zeros(len(X)), batch_size, shuffle=False):
        out.append(model(xb.to(device)).argmax(dim=1).cpu())
    return torch.cat(out).numpy()


def evaluate(model, X, y):
    """Accuracy and balanced accuracy."""
    pred = predict(model, X)
    return {"accuracy": float(np.mean(pred == y)), "balanced_accuracy": float(balanced_accuracy_score(y, pred))}


def train_classifier(
    model, X_train, y_train, X_val, y_val, epochs=15, lr=3e-4, batch_size=128, seed=0, device=None, verbose=True
):
    """Adam + cross-entropy, as in the original; returns per-epoch history.

    Fixed from the original code: validation ran without ``torch.no_grad`` and
    with ``shuffle=True, drop_last=True``, so part of the validation set was
    skipped at random at each epoch.
    """
    torch.manual_seed(seed)
    device = device or pick_device()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=3e-4)
    criterion = nn.CrossEntropyLoss()
    train_loader = _loader(X_train, y_train, batch_size, shuffle=True, seed=seed)

    history = {"train_loss": [], "train_accuracy": [], "val_accuracy": []}
    for epoch in range(epochs):
        model.train()
        losses, correct, seen = [], 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            correct += (logits.argmax(dim=1) == yb).sum().item()
            seen += len(yb)
        val = evaluate(model, X_val, y_val)
        history["train_loss"].append(float(np.mean(losses)))
        history["train_accuracy"].append(correct / seen)
        history["val_accuracy"].append(val["accuracy"])
        if verbose and ((epoch + 1) % 5 == 0 or epoch == 0):
            print(
                f"epoch {epoch + 1:3d}  loss {history['train_loss'][-1]:.3f}  "
                f"train acc {history['train_accuracy'][-1]:.3f}  test acc {val['accuracy']:.3f}"
            )
    return history
