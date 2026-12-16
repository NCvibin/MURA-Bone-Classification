import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, recall_score

from attention_mil import MILModel
from mil_dataset import StudyBagDataset, load_features
from train_mil import ABNORMAL, OUT

METHODS = ["view_average", "mean", "max", "attention"]
LABELS = {"view_average": "View average (Alg. 1)", "mean": "Mean pooling",
          "max": "Max pooling", "attention": "Attention (Alg. 2)"}
COLORS = {"view_average": "#9aa0a6", "mean": "#257de0", "max": "#f47230", "attention": "#00b894"}
SEEDS = range(5)
FIGS = OUT / "figs"


def view_group(n):
    return "4+" if n >= 4 else str(n)


def test_probs():
    runs = {"view_average": [np.load(OUT / "view_average_test_probs.npy")]}
    for m in ["mean", "max", "attention"]:
        runs[m] = [torch.load(OUT / f"{m}_seed{s}_test.pt", weights_only=False)["probs"] for s in SEEDS]
    return runs


def breakdown(info, runs, by, metric):
    rows = []
    for group, idx in info.groupby(by).groups.items():
        idx = np.asarray(idx)
        y = info.label.to_numpy()[idx]
        for method, seeds in runs.items():
            scores = []
            for probs in seeds:
                p = probs[idx]
                if metric == "macro_f1":
                    scores.append(f1_score(y, p.argmax(1), average="macro"))
                else:  
                    y_abn = y % 2
                    if y_abn.sum() == 0:
                        continue
                    scores.append(recall_score(y_abn, (p[:, ABNORMAL].sum(1) >= 0.5).astype(int)))
            if scores:
                rows.append({by: group, "method": method, "n_studies": len(idx),
                             f"{metric}_mean": np.mean(scores), f"{metric}_std": np.std(scores)})
    return pd.DataFrame(rows)


def weight_spread(info):
    rows = []
    for s in SEEDS:
        weights = torch.load(OUT / f"attention_seed{s}_test.pt", weights_only=False)["weights"]
        for i, w in enumerate(weights):
            if len(w) < 2:
                continue
            ent = -(w * np.log(w + 1e-12)).sum() / np.log(len(w))
            rows.append({"seed": s, "n_views": len(w), "abnormal": info.abnormal[i],
                         "norm_entropy": ent, "top_weight": w.max(), "uniform_weight": 1 / len(w)})
    df = pd.DataFrame(rows)
    df["view_group"] = df.n_views.map(view_group)
    return df.groupby(["view_group", "abnormal"])[["norm_entropy", "top_weight", "uniform_weight"]].mean().round(3)


@torch.no_grad()
def faithfulness(features, test_ds):
    rows = []
    rng = np.random.default_rng(0)
    for s in SEEDS:
        model = MILModel("attention")
        model.load_state_dict(torch.load(OUT / f"attention_seed{s}_model.pt", weights_only=True))
        model.eval()

        def p_abn(x):
            logits, w = model(x.unsqueeze(0), torch.ones(1, len(x), dtype=torch.bool))
            return torch.softmax(logits, 1)[0, ABNORMAL].sum().item(), w[0]

        for i in range(len(test_ds)):
            x = test_ds[i][0]
            if len(x) < 2:
                continue
            full, w = p_abn(x)
            top = int(w.argmax())
            rand = int(rng.integers(len(x)))
            keep = lambda k: torch.cat([x[:k], x[k + 1:]])
            p_top, p_rand = p_abn(keep(top))[0], p_abn(keep(rand))[0]
            rows.append({"seed": s, "n_views": len(x),
                         "delta_top": abs(full - p_top), "delta_random": abs(full - p_rand),
                         "flip_top": (full >= 0.5) != (p_top >= 0.5),
                         "flip_random": (full >= 0.5) != (p_rand >= 0.5)})
    df = pd.DataFrame(rows)
    per_seed = df.groupby("seed")[["delta_top", "delta_random", "flip_top", "flip_random"]].mean()
    return per_seed.agg(["mean", "std"]).round(4), len(df) // len(SEEDS)


def bar_chart(df, by, order, value, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    width = 0.8 / len(METHODS)
    x = np.arange(len(order))
    for k, m in enumerate(METHODS):
        sub = df[df.method == m].set_index(by).reindex(order)
        ax.bar(x + (k - 1.5) * width, sub[f"{value}_mean"], width * 0.92, yerr=sub[f"{value}_std"],
               color=COLORS[m], label=LABELS[m], error_kw={"elinewidth": 1, "ecolor": "#555555"})
    n = df.drop_duplicates(by).set_index(by).reindex(order).n_studies
    ax.set_xticks(x, [f"{g}\n(n={int(c)})" for g, c in zip(order, n)])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    lo = np.nanmin(df[f"{value}_mean"]) - 0.08
    ax.set_ylim(max(0, lo), min(1, np.nanmax(df[f"{value}_mean"]) + 0.05))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    features, index = load_features()
    test_ds = StudyBagDataset(features, index, "test")
    info = test_ds.info.copy()
    info["view_group"] = info.n_views.map(view_group)
    runs = test_probs()

    views = breakdown(info, runs, "view_group", "macro_f1")
    views.to_csv(OUT / "by_views.csv", index=False)
    print("\n=== Macro-F1 by number of views (mean over seeds) ===")
    print(views.pivot(index="view_group", columns="method", values="macro_f1_mean")[METHODS].round(3).to_string())

    regions = breakdown(info, runs, "region", "abn_recall")
    regions.to_csv(OUT / "by_region.csv", index=False)
    print("\n=== Abnormal recall by region (mean over seeds) ===")
    print(regions.pivot(index="region", columns="method", values="abn_recall_mean")[METHODS].round(3).to_string())

    spread = weight_spread(info)
    spread.to_csv(OUT / "weight_spread.csv")
    print("\n=== Attention weight spread, multi-view studies (1.0 entropy = uniform) ===")
    print(spread.to_string())

    faith, n = faithfulness(features, test_ds)
    faith.to_csv(OUT / "faithfulness.csv")
    print(f"\n=== Faithfulness on {n} multi-view test studies (mean and std over seeds) ===")
    print(faith.to_string())

    bar_chart(views, "view_group", ["1", "2", "3", "4+"], "macro_f1", "Macro-F1 (test)",
              "Macro-F1 by number of views per study", FIGS / "macro_f1_by_views.png")
    region_order = sorted(info.region.unique())
    bar_chart(regions, "region", region_order, "abn_recall", "Abnormal recall (test)",
              "Abnormal recall by body region", FIGS / "abn_recall_by_region.png")
    print(f"\nFigures saved to {FIGS}")


if __name__ == "__main__":
    main()