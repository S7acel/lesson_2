"""Задание 2: обработка CSV и обучение на реальных данных."""
import pandas as pd
import torch
from sklearn.datasets import load_diabetes, load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, accuracy_score
from torch.utils.data import Dataset
from torch import nn
from utils import ROOT, LinearRegression, LogisticRegression, train, predict, plot_loss

def create_csv():
    """Экспорт встроенных реальных датасетов в CSV."""
    for name, loader in [("diabetes", load_diabetes),
                         ("breast_cancer", load_breast_cancer),
                         ("iris", load_iris)]:
        data = loader(as_frame=True)
        data.frame.to_csv(ROOT / "data" / f"{name}.csv", index=False)

class CSVDataset(Dataset):
    """Чтение CSV, нормализация чисел и кодирование категорий."""
    def __init__(self, path, target="target", task="regression",
                 indices=None, preprocessor=None, encoder=None):
        df = pd.read_csv(path)
        if indices is not None:
            df = df.iloc[indices]
        x, y = df.drop(columns=target), df[target]
        if preprocessor is None:
            num = x.select_dtypes(include="number").columns.tolist()
            cat = [c for c in x.columns if c not in num]
            preprocessor = ColumnTransformer([
                ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat)
            ])
            features = preprocessor.fit_transform(x)
        else:
            features = preprocessor.transform(x)
        self.preprocessor = preprocessor
        self.encoder = encoder
        self.X = torch.tensor(features, dtype=torch.float32)
        if task == "regression":
            self.y = torch.tensor(y.to_numpy(), dtype=torch.float32).reshape(-1, 1)
        else:
            if encoder is None:
                self.encoder = LabelEncoder().fit(y)
            labels = self.encoder.transform(y)
            self.y = torch.tensor(labels, dtype=torch.long)
            if task == "binary":
                self.y = self.y.float().reshape(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]

def split_csv(name, task):
    """Разделение данных до настройки предобработки."""
    path = ROOT / "data" / f"{name}.csv"
    y = pd.read_csv(path)["target"]
    strat = y if task != "regression" else None
    a, test = train_test_split(range(len(y)), test_size=.2, random_state=42, stratify=strat)
    tr, va = train_test_split(a, test_size=.25, random_state=42,
                              stratify=y.iloc[a] if strat is not None else None)
    train_ds = CSVDataset(path, task=task, indices=tr)
    shared = dict(task=task, preprocessor=train_ds.preprocessor, encoder=train_ds.encoder)
    return train_ds, CSVDataset(path, indices=va, **shared), CSVDataset(path, indices=test, **shared)

def main():
    create_csv()
    for name, task in [("diabetes", "regression"), ("breast_cancer", "binary")]:
        torch.manual_seed(42)
        tr, va, te = split_csv(name, task)
        n = tr.X.shape[1]
        if task == "regression":
            model, criterion = LinearRegression(n), nn.MSELoss()
            lr = .1
        else:
            model, criterion = LogisticRegression(n), nn.BCEWithLogitsLoss()
            lr = .01
        h = train(model, tr, va, criterion, lr=lr, epochs=300)
        p = predict(model, te)
        score = mean_squared_error(te.y, p) if task == "regression" else accuracy_score(te.y, p > 0)
        print(name, "MSE" if task == "regression" else "accuracy", score)
        torch.save(model.state_dict(), ROOT / "models" / f"{name}.pth")
        plot_loss(h, f"{name}_loss.png")

if __name__ == "__main__":
    main()
