"""Métricas de detecção e escolha de limiar."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


def best_threshold(y, score, grid=None):
    """Limiar que maximiza o F1 (usado no conjunto de validação)."""
    if grid is None:
        grid = np.unique(np.quantile(score, np.linspace(0, 1, 1001)))
    f1 = [f1_score(y, score >= t, zero_division=0) for t in grid]
    i = int(np.argmax(f1))
    return float(grid[i]), float(f1[i])


def summary(y, pred):
    return {"precisao": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "matriz": confusion_matrix(y, pred, labels=[0, 1])}


def recall_by_bin(meta, preds, col, bins):
    """Recall de cada método por faixa de `col`, só entre os terremotos."""
    eq = meta["label"].values == 1
    cats = pd.cut(meta.loc[eq, col], bins)
    rows = []
    for c in cats.cat.categories:
        m = (cats == c).values
        row = {"faixa": str(c), "n": int(m.sum())}
        for name, p in preds.items():
            row[name] = float(p[eq][m].mean()) if m.sum() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
