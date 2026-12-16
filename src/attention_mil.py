import torch
import torch.nn as nn


class GatedAttentionPool(nn.Module):
    """Learns one weight per view; weights are positive and sum to 1 over the real views."""

    def __init__(self, in_dim=1664, hidden=128):
        super().__init__()
        self.V = nn.Linear(in_dim, hidden)  
        self.U = nn.Linear(in_dim, hidden)  
        self.w = nn.Linear(hidden, 1)       

    def forward(self, h, mask):
        # h: [batch, views, 1664]   mask: [batch, views], True = real view
        # Q1: [batch, views, 1] -> squeeze -> [batch, views]
        scores = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        z = torch.bmm(weights.unsqueeze(1), h).squeeze(1)   # weighted sum -> [batch, 1664]
        return z, weights


class MeanPool(nn.Module):
    """Baseline: every real view gets the same fixed weight, 1/m."""

    def forward(self, h, mask):
        weights = mask.float() / mask.sum(1, keepdim=True)  #mask / number of real views
        z = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
        return z, weights


class MaxPool(nn.Module):
    """Baseline: for each feature, keep the largest value across the real views."""

    def forward(self, h, mask):
        z = h.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values
        return z, None


class MILModel(nn.Module):
    """Pooling -> dropout -> linear classifier. Only the pooling differs between methods."""

    def __init__(self, pooling="attention", in_dim=1664, n_classes=14, dropout=0.25):
        super().__init__()
        if pooling == "attention":
            self.pool = GatedAttentionPool(in_dim)
        elif pooling == "mean":
            self.pool = MeanPool()
        elif pooling == "max":
            self.pool = MaxPool()
        else:
            raise ValueError(f"Unknown pooling '{pooling}'")
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_dim, n_classes)

    def forward(self, h, mask):
        z, weights = self.pool(h, mask)
        return self.classifier(self.dropout(z)), weights 


if __name__ == "__main__":
    from mil_dataset import StudyBagDataset, load_features, make_loader

    features, index = load_features()
    x, mask, labels, ids = next(iter(make_loader(StudyBagDataset(features, index, "val"), batch_size=4)))
    print("views per study:", mask.sum(1).tolist())
    for pooling in ["attention", "mean", "max"]:
        model = MILModel(pooling).eval()
        logits, weights = model(x, mask)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n{pooling}: logits {tuple(logits.shape)}, {n_params:,} parameters")
        if weights is not None:
            print("  weights, first study:", [round(w, 3) for w in weights[0].tolist()])
            print("  each study's weights sum to:", [round(s, 3) for s in weights.sum(1).tolist()])
            print("  total weight on padding:", round(weights[~mask].sum().item(), 6))