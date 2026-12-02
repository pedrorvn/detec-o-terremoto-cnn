"""Prepara o subconjunto do STEAD usado no projeto.

Uso (a partir da raiz do repositório):
    python -m src.prepare_data

Baixa os metadados (cerca de 400 MB), escolhe 5000 terremotos e 5000 ruídos,
divide por estação e baixa só esses traços (cerca de 720 MB) para data/stead/.
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd

from src.data import (bucket_offsets, download_metadata, download_waveforms,
                      load_metadata)
from src.subset import build_subset


def main(data_dir="data/stead", n_per_class=5000, seed=0):
    meta_path = os.path.join(data_dir, "metadata.csv")
    print("1/4 metadados")
    download_metadata(meta_path)
    meta = load_metadata(meta_path)

    print("2/4 escolha do subconjunto")
    sub = build_subset(meta, n_per_class, seed=seed)

    print("3/4 posição dos buckets no arquivo remoto")
    offs = bucket_offsets(sub["bucket"].unique(), os.path.join(data_dir, "bucket_offsets.json"))

    print("4/4 download das formas de onda")
    x = download_waveforms(sub, os.path.join(data_dir, "subset.h5"), offs)

    sub.to_csv(os.path.join(data_dir, "subset.csv"), index=False)
    clean(data_dir, sub, x)


def bad_traces(x, p_arrival=None):
    """Marca traços com canal morto ou com lacunas.

    Canal morto: uma componente inteira zerada (quase sempre ruído no STEAD).
    Lacuna: 2 s ou mais quase sem sinal (desvio padrão abaixo de 1% do nível do
    ruído do traço) em alguma componente. Nos terremotos o nível do ruído é medido
    só antes da onda P; se fosse medido no traço todo, num terremoto forte o evento
    dominaria a referência e o ruído normal antes da P pareceria uma lacuna.
    """
    dead = (np.abs(x).max(axis=2) == 0).any(axis=1)
    xc = x - np.median(x, axis=2, keepdims=True)
    w = xc.reshape(len(x), 3, 60, 100).std(-1)          # desvio padrão em janelas de 1 s
    ref = np.median(w, axis=2)                           # ruído: todas as janelas
    if p_arrival is not None:
        for i, p in enumerate(p_arrival):
            n_pre = int(p // 100) if np.isfinite(p) else 0
            if n_pre >= 2:                               # terremoto: só janelas antes da P
                ref[i] = np.median(w[i, :, :n_pre], axis=1)
    low = w < 0.01 * np.maximum(ref[..., None], 1e-12)
    gap = (low.sum(axis=2) >= 2).any(axis=1)
    return dead, gap & ~dead


def clean(data_dir, sub, x):
    p = sub["trace_p_arrival_sample"].where(sub["label"] == 1).values.astype(float)
    dead, gap = bad_traces(x, p)
    bad = dead | gap
    print(f"removidos {dead.sum()} traços com componente zerada e {gap.sum()} com lacunas")
    print(pd.crosstab(sub.loc[bad, "subset"], sub.loc[bad, "label"]))
    sub, x = sub[~bad].reset_index(drop=True), x[~bad]
    with h5py.File(os.path.join(data_dir, "subset.h5"), "w") as h:
        h.create_dataset("x", data=x)
        h["x"].attrs["components"] = "ZNE"
        h["x"].attrs["sampling_rate"] = 100
    sub.to_csv(os.path.join(data_dir, "subset.csv"), index=False)
    print("pronto:", x.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/stead")
    ap.add_argument("--n-per-class", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.data_dir, a.n_per_class, a.seed)
