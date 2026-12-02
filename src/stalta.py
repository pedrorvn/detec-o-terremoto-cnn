"""Detector clássico STA/LTA (ObsPy) na componente vertical."""
import numpy as np
from obspy.signal.trigger import classic_sta_lta

FS = 100


def stalta_score(z, sta=1.0, lta=10.0, fs=FS):
    """Maior razão STA/LTA de cada traço. z: (N, n_amostras), já filtrado.

    O ObsPy deixa a razão zerada nas primeiras `lta` amostras, então elas não contam.
    """
    nsta, nlta = int(sta * fs), int(lta * fs)
    scores = np.empty(len(z))
    for i, tr in enumerate(z):
        cft = classic_sta_lta(tr.astype(np.float64), nsta, nlta)
        scores[i] = cft[nlta:].max()
    return scores


def stalta_curve(z, sta=1.0, lta=10.0, fs=FS):
    """Função característica de um traço, para as figuras."""
    return classic_sta_lta(z.astype(np.float64), int(sta * fs), int(lta * fs))
