"""Задание 1: регуляризация, early stopping, мультиклассовые метрики."""
import matplotlib.pyplot as plt
import torch
from torch import nn
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay)
from utils import ROOT, LinearRegression, LogisticRegression, train, predict, plot_loss
from homework_datasets import create_csv, split_csv

def classification_metrics(y, probabilities):
    """Macro-метрики и ROC-AUC one-vs-rest для многоклассовой модели."""
    pred = probabilities.argmax(dim=1)
    return {
        "precision": precision_score(y, pred, average="macro", zero_division=0),
        "recall": recall_score(y, pred, average="macro", zero_division=0),
        "f1": f1_score(y, pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities.numpy(), multi_class="ovr", average="macro")
    }

def main():
    create_csv()
    torch.manual_seed(42)
    tr, va, te = split_csv("diabetes", "regression")
    linear = LinearRegression(tr.X.shape[1])
    h = train(linear, tr, va, nn.MSELoss(), lr=.1, epochs=300,
              l1=.001, l2=.001, patience=20)
    print("Test MSE:", nn.MSELoss()(predict(linear, te), te.y).item())
    torch.save(linear.state_dict(), ROOT / "models" / "regularized.pth")
    plot_loss(h, "regularized.png")

    tr, va, te = split_csv("iris", "multiclass")
    model = LogisticRegression(tr.X.shape[1], classes=3)
    h = train(model, tr, va, nn.CrossEntropyLoss())
    p = predict(model, te).softmax(dim=1)
    print(classification_metrics(te.y, p))
    ConfusionMatrixDisplay.from_predictions(te.y, p.argmax(1))
    plt.tight_layout()
    plt.savefig(ROOT / "plots" / "confusion_matrix.png")
    plt.close()
    torch.save(model.state_dict(), ROOT / "models" / "multiclass.pth")
    plot_loss(h, "multiclass.png")

if __name__ == "__main__":
    main()
