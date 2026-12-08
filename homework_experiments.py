"""Задание 3: сравнение гиперпараметров и новых признаков."""
from itertools import product
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import accuracy_score
from homework_datasets import create_csv, split_csv
from utils import ROOT, LogisticRegression, train, predict

def feature_engineering(tr, va, te):
    """Квадраты, попарные произведения, среднее и дисперсия."""
    poly = PolynomialFeatures(degree=2, include_bias=False).fit(tr.X)
    def transform(ds):
        x = ds.X
        p = torch.tensor(poly.transform(x), dtype=torch.float32)
        return torch.cat([p, x.mean(1, keepdim=True),
                          x.var(1, keepdim=True, unbiased=False)], dim=1)
    scaler = StandardScaler().fit(transform(tr))
    return [TensorDataset(torch.tensor(scaler.transform(transform(ds)),
                           dtype=torch.float32), ds.y) for ds in (tr, va, te)]

def fit_score(tr, va, lr=.01, batch=32, opt="Adam"):
    torch.manual_seed(42)
    model = LogisticRegression(tr[:][0].shape[1])
    train(model, tr, va, nn.BCEWithLogitsLoss(), lr=lr,
          batch=batch, optimizer=opt, epochs=80)
    return model, accuracy_score(va[:][1], predict(model, va) > 0)

def main():
    create_csv()
    tr, va, te = split_csv("breast_cancer", "binary")
    rows = []
    for lr, batch, opt in product([.001, .01, .1], [16, 32, 64],
                                  ["SGD", "Adam", "RMSprop"]):
        _, score = fit_score(tr, va, lr, batch, opt)
        rows.append(dict(lr=lr, batch=batch, optimizer=opt, val_accuracy=score))
    df = pd.DataFrame(rows).sort_values("val_accuracy", ascending=False)
    df.to_csv(ROOT / "plots" / "hyperparameters.csv", index=False)
    print(df.to_string(index=False))
    df.groupby("optimizer")["val_accuracy"].mean().plot.bar()
    plt.ylabel("Mean validation accuracy")
    plt.tight_layout()
    plt.savefig(ROOT / "plots" / "optimizers.png")
    plt.close()
    best = df.iloc[0]
    args = (float(best.lr), int(best.batch), best.optimizer)
    base, _ = fit_score(tr, va, *args)
    a, b, c = feature_engineering(tr, va, te)
    enhanced, _ = fit_score(a, b, *args)
    scores = [accuracy_score(te.y, predict(base, te) > 0),
              accuracy_score(c[:][1], predict(enhanced, c) > 0)]
    print(dict(base=scores[0], engineered=scores[1]))
    plt.bar(["Base", "Engineered"], scores)
    plt.ylabel("Test accuracy")
    plt.ylim(0, 1)
    plt.savefig(ROOT / "plots" / "features.png")
    plt.close()

if __name__ == "__main__":
    main()
