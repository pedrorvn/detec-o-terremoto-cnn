"""Acesso ao STEAD hospedado pelo SeisBench, baixando só os traços escolhidos.

O SeisBench guarda o STEAD em um único HDF5 de 91 GB, com os traços em blocos
("buckets") de 1024 x 3 x 6000 float32 sem compressão. Como o servidor aceita
leitura por faixa de bytes, cada traço pode ser baixado sozinho (72 KB).
"""
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm

BASE_URL = "https://hifis-storage.desy.de:2880/Helmholtz/HelmholtzAI/SeisBench/datasets/stead/"
WAVE_URL = BASE_URL + "waveforms.hdf5"
META_URL = BASE_URL + "metadata.csv"
N_SAMPLES = 6000          # 60 s a 100 Hz
TRACE_BYTES = 3 * N_SAMPLES * 4
COMPONENTS = "ZNE"        # ordem dos canais no arquivo do SeisBench


def download_metadata(path):
    """Baixa o metadata.csv do STEAD (cerca de 400 MB), se ainda não existir."""
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with requests.get(META_URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(path + ".part", "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(path + ".part", path)


BASE_COLS = ["trace_name", "trace_name_original", "station_network_code", "station_code",
             "trace_category", "trace_snr_db", "trace_channel"]


def load_metadata(path, extra_cols=None):
    """Lê o CSV e cria colunas auxiliares (bucket, índice no bucket, SNR médio).

    Com `extra_cols`, lê só as colunas básicas mais essas (economiza memória).
    """
    usecols = None if extra_cols is None else BASE_COLS + list(extra_cols)
    meta = pd.read_csv(path, low_memory=False, usecols=usecols)
    loc = meta["trace_name"].str.extract(r"^(bucket\d+)\$(\d+),")
    meta["bucket"] = loc[0]
    meta["index_in_bucket"] = loc[1].astype(int)
    # 44 traços da estação SABA vêm sem rede no CSV; o nome original diz que é "NA"
    net = meta["station_network_code"].fillna(
        meta["trace_name_original"].str.extract(r"^[^.]+\.([^_]+)_")[0])
    meta["station"] = net + "." + meta["station_code"]
    meta["label"] = (meta["trace_category"] == "earthquake_local").astype(int)
    meta["snr_db"] = meta["trace_snr_db"].map(_mean_snr)
    return meta


def _mean_snr(s):
    """O SNR vem como texto com um valor por componente, ex. '[56.0 55.0 47.3]'."""
    if not isinstance(s, str):
        return np.nan
    vals = np.array(s.strip("[]").split(), dtype=float)
    return float(np.nanmean(vals)) if len(vals) else np.nan


def _offsets_worker(buckets):
    import fsspec
    f = fsspec.open(WAVE_URL, "rb", block_size=64 * 1024).open()
    h = h5py.File(f, "r")
    out = {}
    for b in buckets:
        d = h["data"][b]
        out[b] = [int(d.id.get_offset()), int(d.shape[0])]
    return out


def bucket_offsets(buckets, cache_path, n_proc=8):
    """Posição (em bytes) de cada bucket dentro do HDF5 remoto, com cache em JSON."""
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
    todo = sorted(set(buckets) - set(cache))
    if todo:
        parts = [todo[i::n_proc] for i in range(n_proc)]
        with ProcessPoolExecutor(n_proc) as ex:
            for res in ex.map(_offsets_worker, parts):
                cache.update(res)
        with open(cache_path, "w") as f:
            json.dump(cache, f)
    return cache


def download_waveforms(sel, out_path, offsets, n_threads=16):
    """Baixa os traços de `sel` e salva um HDF5 local com o array (N, 3, 6000)."""
    x = fetch_traces(sel, offsets, n_threads)
    with h5py.File(out_path, "w") as h:
        h.create_dataset("x", data=x)
        h["x"].attrs["components"] = COMPONENTS
        h["x"].attrs["sampling_rate"] = 100
    return x


def fetch_traces(sel, offsets, n_threads=16, progress=True):
    """Baixa os traços de `sel` direto do servidor e devolve o array (N, 3, 6000)."""
    local = threading.local()   # uma sessão HTTP por thread

    def get(row):
        if not hasattr(local, "s"):
            local.s = requests.Session()
        start = offsets[row.bucket][0] + row.index_in_bucket * TRACE_BYTES
        for _ in range(5):
            try:
                r = local.s.get(WAVE_URL, timeout=(10, 20),
                                headers={"Range": f"bytes={start}-{start + TRACE_BYTES - 1}"})
                if r.status_code == 206 and len(r.content) == TRACE_BYTES:
                    return np.frombuffer(r.content, "<f4").reshape(3, N_SAMPLES)
            except requests.RequestException:
                pass
        raise RuntimeError(f"falha ao baixar {row.trace_name}")

    rows = list(sel.itertuples())
    x = np.empty((len(rows), 3, N_SAMPLES), np.float32)
    with ThreadPoolExecutor(n_threads) as ex:
        it = ex.map(get, rows)
        if progress:
            it = tqdm(it, total=len(rows), desc="traços")
        for i, w in enumerate(it):
            x[i] = w
    return x


def load_subset(data_dir):
    """Lê o subconjunto já baixado: (metadados, formas de onda)."""
    meta = pd.read_csv(os.path.join(data_dir, "subset.csv"), low_memory=False)
    with h5py.File(os.path.join(data_dir, "subset.h5"), "r") as h:
        x = h["x"][:]
    return meta, x
