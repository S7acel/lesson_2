"""Общие функции обучения и сохранения результатов."""
import copy
import logging
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
for name in ("data", "models", "plots"):
    (ROOT / name).mkdir(exist_ok=True)

class LinearRegression(nn.Module):
    """Линейная регрессия."""
    def __init__(self, n):
        super().__init__()
        self.linear = nn.Linear(n, 1)

    def forward(self, x):
        return self.linear(x)

class LogisticRegression(nn.Module):
    """Логиты для бинарной или многоклассовой классификации."""
    def __init__(self, n, classes=2):
        super().__init__()
        self.linear = nn.Linear(n, 1 if classes == 2 else classes)

    def forward(self, x):
        return self.linear(x)

def penalty(model, l1=0., l2=0.):
    """Регуляризация весов, без смещений."""
    return sum(l1 * p.abs().sum() + l2 * p.square().sum()
               for p in model.parameters() if p.ndim > 1)

def train(model, train_ds, val_ds, criterion, lr=.01, batch=32,
          optimizer="Adam", epochs=150, patience=15, l1=0., l2=0.):
    """Обучение с ранней остановкой по validation loss."""
    model.to(DEVICE)
    opt = getattr(torch.optim, optimizer)(model.parameters(), lr=lr)
    loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    best, stale, state = float("inf"), 0, copy.deepcopy(model.state_dict())
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = criterion(model(x), y) + penalty(model, l1, l2)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        model.eval()
        with torch.no_grad():
            x, y = val_ds[:]
            val = criterion(model(x.to(DEVICE)), y.to(DEVICE)).item()
        history.append((total / len(train_ds), val))
        if epoch % 20 == 0:
            logging.info("epoch=%d train=%.4f val=%.4f", epoch+1, history[-1][0], val)
        if val < best - 1e-6:
            best, stale = val, 0
            state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    return history

def predict(model, ds):
    """Предсказания в CPU-тензоре."""
    model.eval()
    with torch.no_grad():
        return model(ds[:][0].to(DEVICE)).cpu()

def plot_loss(history, name):
    """График обучения базовой модели."""
    plt.plot([x[0] for x in history], label="train")
    plt.plot([x[1] for x in history], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "plots" / name)
    plt.close()
