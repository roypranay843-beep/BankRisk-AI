import copy
import torch
from torch import nn
import numpy as np
from sklearn.metrics import log_loss


class Network(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.tab = nn.Sequential(
            nn.Linear(width, 48),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(48, 16),
            nn.ReLU(),
        )
        if kind != "ANN":
            self.lstm = (nn.GRU if kind == "GRU" else nn.LSTM)(3, 16, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(32 if kind == "Hybrid" else 16, 1)
        )

    def forward(self, x, h):
        parts = []
        if self.kind not in ("LSTM", "GRU"):
            parts.append(self.tab(x))
        if self.kind != "ANN":
            parts.append(self.lstm(h)[0][:, -1])
        return self.head(torch.cat(parts, 1)).flatten()


@torch.no_grad()
def predict(net, x, h, draws=1):
    net.train(draws > 1)
    samples = []
    for _ in range(draws):
        samples.append(
            torch.cat(
                [net(u, v).sigmoid() for u, v in zip(x.split(4096), h.split(4096))]
            )
            .cpu()
            .numpy()
        )
    net.eval()
    return np.array(samples, dtype=float)


def fit(kind, X, H, y, tr, val, epochs):
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, h, target = [
        torch.as_tensor(t, dtype=torch.float32, device=device) for t in (X, H, y)
    ]
    net = Network(X.shape[1], kind).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    loss = nn.BCEWithLogitsLoss()
    best = float("inf")
    trace = []
    for ep in range(epochs):
        net.train()
        order = torch.as_tensor(tr, device=device)[
            torch.randperm(len(tr), device=device)
        ]
        for i in order.split(512):
            opt.zero_grad()
            cost = loss(net(x[i], h[i]), target[i])
            cost.backward()
            opt.step()
        score = log_loss(y[val], predict(net, x[val], h[val])[0].clip(1e-7, 1 - 1e-7))
        trace.append(score)
        if score < best:
            best = score
            checkpoint = copy.deepcopy(net.state_dict())
            step = ep
        elif ep - step >= 4:
            break
    net.load_state_dict(checkpoint)
    return net.cpu(), trace
