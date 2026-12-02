"""Pré-processamento das formas de onda e cálculo dos espectrogramas."""
import numpy as np
from scipy import signal

FS = 100.0


def bandpass(x, fmin=1.0, fmax=45.0, order=4, fs=FS):
    """Remove a média e aplica passa-banda Butterworth de fase zero no último eixo."""
    x = x - x.mean(axis=-1, keepdims=True)
    sos = signal.butter(order, [fmin, fmax], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def normalize(x):
    """Divide cada traço pelo maior valor absoluto das três componentes."""
    peak = np.abs(x).max(axis=(-2, -1), keepdims=True)
    return x / np.maximum(peak, 1e-12)


def preprocess(x):
    return normalize(bandpass(x))


def spectrogram(x, nperseg=100, noverlap=50, fmin=1.0, fmax=45.0, fs=FS):
    """Log do espectrograma de cada componente, empilhado como imagem de 3 canais.

    Janela de 1 s com 50% de sobreposição: saída (N, 3, 45, 119) para traços de 60 s.
    """
    f, t, s = signal.spectrogram(x, fs=fs, nperseg=nperseg, noverlap=noverlap,
                                 axis=-1, mode="psd")
    keep = (f >= fmin) & (f <= fmax)
    s = np.log10(s[..., keep, :] + 1e-10)
    return s.astype(np.float32), f[keep], t


def roll_crossfade(tr, k, L=100):
    """Rola o traço k amostras para a direita, emendando fim e começo com uma
    transição suave de L amostras (pesos cos/sin), para a emenda não virar um degrau."""
    n = tr.shape[-1]
    th = np.linspace(0, np.pi / 2, L)
    blend = tr[..., n - L:] * np.cos(th) + tr[..., :L] * np.sin(th)
    return np.concatenate([tr[..., n - k:n - L], blend, tr[..., L:L + n - k]], axis=-1)


def shift_traces(x, meta, seed=0, pmin=2000, pmax=5000, L=100):
    """Versão deslocada dos traços.

    Nos terremotos a onda P passa para uma posição sorteada entre pmin e pmax amostras
    (20 a 50 s); os ruídos são deslocados por um valor qualquer. Serve para testar se
    o detector depende da posição do evento na janela.
    """
    rng = np.random.default_rng(seed)
    out = np.empty_like(x)
    n = x.shape[-1]
    p = meta["trace_p_arrival_sample"].values
    for i in range(len(x)):
        if meta["label"].values[i] == 1:
            k = int(rng.integers(pmin, pmax)) - int(p[i]) + L   # P cai em k + p - L
        else:
            k = int(rng.integers(L, n))
        out[i] = roll_crossfade(x[i], k, L)
    return out


def batch_spectrograms(x, batch=500):
    """Aplica pré-processamento e espectrograma em lotes para economizar memória."""
    out = []
    for i in range(0, len(x), batch):
        s, f, t = spectrogram(preprocess(x[i:i + batch]))
        out.append(s)
    return np.concatenate(out), f, t
