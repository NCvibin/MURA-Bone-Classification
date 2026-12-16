from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

FEATURE_DIR = Path("data/features")
FEATURES_FILE = "features_densenet169_ce.npy"
INDEX_FILE = "features_densenet169_ce_index.csv"


def load_features(feature_dir=FEATURE_DIR):
    """Row i of the index CSV describes row i of the feature array."""
    features = np.load(Path(feature_dir) / FEATURES_FILE)
    index = pd.read_csv(Path(feature_dir) / INDEX_FILE)
    if len(features) != len(index):
        raise ValueError(f"{len(features)} feature rows but {len(index)} index rows")
    return features, index


class StudyBagDataset(Dataset):
    """One item = one study: (features [n_views, 1664], 14-class label, bag id)."""

    def __init__(self, features, index, split):
        rows = index[index.split == split]
        if rows.empty:
            raise ValueError(f"No rows for split '{split}'")
        self.features = features
        self.bags = []
        for study, group in rows.groupby("study", sort=True):
            self.bags.append({
                "study": study,
                "rows": group.index.to_numpy(),      #
                "label": int(group.joint.iloc[0]),  
                "abnormal": int(group.abnormal.iloc[0]),
                "region": group.body_part.iloc[0],
                "n_views": len(group),
            })
        self.info = pd.DataFrame([{k: v for k, v in b.items() if k != "rows"} for b in self.bags])

    def __len__(self):
        return len(self.bags)

    def __getitem__(self, i):
        bag = self.bags[i]
        x = torch.from_numpy(self.features[bag["rows"]].astype(np.float32))
        return x, bag["label"], i


def collate_bags(batch):
    """Pad studies to the same number of views; mask marks real images (True) vs padding (False)."""
    bags, labels, ids = zip(*batch)
    max_views = max(len(b) for b in bags)
    x = torch.zeros(len(bags), max_views, bags[0].shape[1])
    mask = torch.zeros(len(bags), max_views, dtype=torch.bool)
    for j, b in enumerate(bags):
        x[j, :len(b)] = b
        mask[j, :len(b)] = True
    return x, mask, torch.tensor(labels), torch.tensor(ids)


def make_loader(dataset, batch_size=64, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_bags)


if __name__ == "__main__":
    features, index = load_features()
    for split in ["train", "val", "test"]:
        ds = StudyBagDataset(features, index, split)
        print(f"{split}: {len(ds)} studies, {ds.info.abnormal.sum()} abnormal, "
              f"{(ds.info.n_views == 1).mean():.0%} single-view")
    x, mask, labels, ids = next(iter(make_loader(ds, batch_size=4)))
    print("batch:", tuple(x.shape), "| views per study:", mask.sum(1).tolist(), "| labels:", labels.tolist())