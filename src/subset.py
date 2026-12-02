"""Escolha do subconjunto balanceado e divisão por estação."""
import numpy as np
import pandas as pd

SNR_BINS = [-np.inf, 5, 10, 15, 20, 30, 40, np.inf]
MAG_BINS = [-np.inf, 1, 2, 3, 4, np.inf]


def split_stations(meta, fracs=(0.7, 0.15, 0.15), seed=0):
    """Sorteia cada estação para treino, validação ou teste.

    Assim nenhuma estação aparece em dois conjuntos.
    """
    rng = np.random.default_rng(seed)
    stations = np.sort(meta["station"].unique())
    choice = rng.choice(["train", "val", "test"], size=len(stations), p=fracs)
    return dict(zip(stations, choice))


def stratified_sample(df, n, cols_bins, rng):
    """Amostra n linhas tentando ter o mesmo número em cada célula das faixas.

    Células com poucos registros entram inteiras e a sobra é completada ao acaso.
    """
    cells = df.groupby([pd.cut(df[c], b) for c, b in cols_bins], observed=True)
    groups = [g.index.values for _, g in cells]
    chosen = []
    remaining = n
    # Preenche as células da menor para a maior, dividindo o que falta igualmente
    for k, idx in enumerate(sorted(groups, key=len)):
        take = min(len(idx), remaining // (len(groups) - k))
        chosen.extend(rng.choice(idx, take, replace=False))
        remaining -= take
    if remaining > 0:
        rest = np.setdiff1d(df.index.values, chosen)
        chosen.extend(rng.choice(rest, remaining, replace=False))
    return df.loc[chosen]


CHANNELS = {"HH": 0.75, "EH": 0.25}   # mesma proporção de canais nas duas classes


def build_subset(meta, n_per_class=5000, fracs=(0.7, 0.15, 0.15), seed=0):
    """Subconjunto balanceado, só com canais HH e EH.

    Nos canais BH e SH os terremotos do STEAD não têm energia acima de ~20 Hz nem
    antes da onda P, e os ruídos têm; o canal HN só aparece no ruído. Usar só HH e EH,
    na mesma proporção, evita que a CNN aprenda essas diferenças de registro.
    """
    rng = np.random.default_rng(seed)
    meta = meta[meta["trace_channel"].isin(list(CHANNELS))]
    eq = meta[(meta["label"] == 1) & meta["trace_p_arrival_sample"].notna()
              & meta["source_magnitude"].notna() & meta["snr_db"].notna()]
    noise = meta[meta["label"] == 0]
    pool = pd.concat([eq, noise])
    split_of = split_stations(pool, fracs, seed)
    pool = pool.assign(subset=pool["station"].map(split_of))

    parts = []
    for s, frac in zip(["train", "val", "test"], fracs):
        for ch, share in CHANNELS.items():
            n = int(round(n_per_class * frac * share))
            sel = (pool["subset"] == s) & (pool["trace_channel"] == ch)
            e = pool[sel & (pool["label"] == 1)]
            r = pool[sel & (pool["label"] == 0)]
            parts.append(stratified_sample(e, n, [("snr_db", SNR_BINS), ("source_magnitude", MAG_BINS)], rng))
            parts.append(r.loc[rng.choice(r.index.values, n, replace=False)])
    sub = pd.concat(parts)
    # Ordena por posição no arquivo para o download ficar mais organizado
    return sub.sort_values(["bucket", "index_in_bucket"]).reset_index(drop=True)
