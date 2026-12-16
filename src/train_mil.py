import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from attention_mil import MILModel
from mil_dataset import FEATURE_DIR, StudyBagDataset, collate_bags, load_features, make_loader

OUT = Path("results/mil")
ABNORMAL = list(range(1, 14, 2))  # joint classes 1, 3, ..., 13 are abnormal
METRICS = ["macro_f1", "abn_recall", "abn_kappa", "abn_auc", "ece"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ece(p_abn, y_abn, bins=10):
    conf = np.where(p_abn >= 0.5, p_abn, 1 - p_abn)
    correct = (p_abn >= 0.5) == (y_abn == 1)
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return total


def metrics(probs, labels):
    p_abn = probs[:, ABNORMAL].sum(1)
    y_abn = labels % 2
    pred_abn = (p_abn >= 0.5).astype(int)
    return {
        "macro_f1": f1_score(labels, probs.argmax(1), average="macro"),
        "abn_recall": recall_score(y_abn, pred_abn),
        "abn_kappa": cohen_kappa_score(y_abn, pred_abn),
        "abn_auc": roc_auc_score(y_abn, p_abn),
        "ece": ece(p_abn, y_abn),
    }


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, weights = [], []
    for x, mask, _, _ in loader:
        logits, w = model(x, mask)
        probs.append(torch.softmax(logits, 1).numpy())
        if w is not None:
            weights += [w[j, mask[j]].numpy() for j in range(len(w))]
    return np.concatenate(probs), weights


def train_one(pooling, seed, datasets, val_loader, epochs, lr):
    set_seed(seed)
    model = MILModel(pooling)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    train_loader = DataLoader(datasets["train"], batch_size=64, shuffle=True, collate_fn=collate_bags,
                              generator=torch.Generator().manual_seed(seed))
    val_labels = datasets["val"].info.label.to_numpy()
    best_f1, best_state, best_epoch = -1.0, None, -1
    for epoch in range(epochs):
        model.train()
        for x, mask, y, _ in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x, mask)[0], y)
            loss.backward()
            optimizer.step()
        val_f1 = metrics(predict(model, val_loader)[0], val_labels)["macro_f1"]
        if val_f1 > best_f1:
            best_f1, best_state, best_epoch = val_f1, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_state)
    return model, best_f1, best_epoch


def view_average_baseline(features, test_ds):
    """Algorithm 1's rule: classify each image with Hardik's CE classifier, average per study."""
    path = FEATURE_DIR / "backbone_densenet169_ce.pt"
    if not path.exists():
        print(f"Skipping view-average baseline: {path} not found")
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.state_dict() if hasattr(ckpt, "state_dict") else ckpt
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
    w_key = next(k for k, v in state.items() if torch.is_tensor(v) and tuple(v.shape) == (14, 1664))
    W = state[w_key].float().numpy()
    b = state[w_key.rsplit(".", 1)[0] + ".bias"].float().numpy()
    logits = features.astype(np.float32) @ W.T + b
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return np.stack([p[bag["rows"]].mean(0) for bag in test_ds.bags])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poolings", nargs="+", default=["attention", "mean", "max"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    features, index = load_features()
    datasets = {s: StudyBagDataset(features, index, s) for s in ["train", "val", "test"]}
    val_loader = make_loader(datasets["val"], batch_size=256)
    test_loader = make_loader(datasets["test"], batch_size=256)
    test_labels = datasets["test"].info.label.to_numpy()
    datasets["test"].info.to_csv(OUT / "test_studies.csv", index=False)

    rows = []
    base = view_average_baseline(features, datasets["test"])
    if base is not None:
        rows.append({"method": "view_average", "seed": 0, **metrics(base, test_labels)})
        np.save(OUT / "view_average_test_probs.npy", base)
        print("view_average:", {k: round(v, 3) for k, v in rows[-1].items() if k in METRICS})

    for pooling in args.poolings:
        for seed in range(args.seeds):
            model, val_f1, epoch = train_one(pooling, seed, datasets, val_loader, args.epochs, args.lr)
            probs, weights = predict(model, test_loader)
            rows.append({"method": pooling, "seed": seed, "best_epoch": epoch, "val_macro_f1": val_f1,
                         **metrics(probs, test_labels)})
            torch.save({"probs": probs, "weights": weights}, OUT / f"{pooling}_seed{seed}_test.pt")
            torch.save(model.state_dict(), OUT / f"{pooling}_seed{seed}_model.pt")
            print(f"{pooling} seed {seed}: best epoch {epoch}, val F1 {val_f1:.3f}, "
                  + ", ".join(f"{k} {rows[-1][k]:.3f}" for k in METRICS))

    results = pd.DataFrame(rows)
    results.to_csv(OUT / "test_results.csv", index=False)
    summary = results.groupby("method")[METRICS].agg(["mean", "std"]).round(3)
    summary.to_csv(OUT / "test_summary.csv")
    print("\n=== Test set, mean and std over seeds ===")
    print(summary.to_string())


if __name__ == "__main__":
    main()