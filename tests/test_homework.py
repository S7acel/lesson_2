"""Модульные тесты."""
import pandas as pd
import torch
from utils import LinearRegression, LogisticRegression, penalty
from homework_datasets import CSVDataset
from homework_model_modification import classification_metrics

def test_shapes():
    x = torch.ones(4, 2)
    assert LinearRegression(2)(x).shape == (4, 1)
    assert LogisticRegression(2, 3)(x).shape == (4, 3)

def test_penalty():
    model = LinearRegression(2)
    with torch.no_grad():
        model.linear.weight.fill_(2)
    assert penalty(model, 1, 1).item() == 12

def test_csv(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"num": [1, 2, 3], "cat": ["a", "b", "a"],
                  "target": [0, 1, 0]}).to_csv(path, index=False)
    ds = CSVDataset(path, task="binary")
    assert len(ds) == 3
    assert ds.X.shape == (3, 3)
    assert ds.y.shape == (3, 1)

def test_metrics():
    y = torch.tensor([0, 1, 2])
    p = torch.eye(3)
    assert classification_metrics(y, p)["f1"] == 1
