"""CNN pequena para classificar espectrogramas de 3 canais (terremoto x ruído)."""
import copy
import time

import numpy as np
import torch
from torch import nn


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)


class SpecCNN(nn.Module):
    """3 blocos conv + ReLU + max pooling, camada densa com dropout e uma saída.

    A sigmoide fica dentro da função de custo (BCEWithLogitsLoss), que é a entropia
    cruzada binária calculada de forma numericamente mais estável.
    """

    def __init__(self, in_shape=(3, 45, 119), ch=(16, 32, 64), hidden=64, dropout=0.5):
        super().__init__()
        layers, c_in = [], in_shape[0]
        for c in ch:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        with torch.no_grad():
            n = self.features(torch.zeros(1, *in_shape)).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def predict_proba(model, x, device, batch=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).to(device)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def random_roll(xb, gen):
    """Rola cada espectrograma no eixo do tempo por um número sorteado de quadros.

    No STEAD a onda P chega quase sempre nos primeiros 10 s; sem isso a CNN aprende
    a posição do evento na janela em vez da forma do sinal.
    """
    n, t = xb.shape[0], xb.shape[-1]
    shifts = torch.randint(0, t, (n,), generator=gen)
    idx = (torch.arange(t)[None, :] - shifts[:, None]) % t
    return xb.gather(3, idx[:, None, None, :].expand_as(xb))


def train(model, x_tr, y_tr, x_va, y_va, device, epochs=15, batch=64, lr=1e-3, seed=0,
          augment=False):
    """Treino com Adam; guarda os pesos da época com menor perda de validação."""
    set_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    xt, yt = torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.float32))
    xv, yv = torch.from_numpy(x_va).to(device), torch.from_numpy(y_va.astype(np.float32)).to(device)
    hist, best, best_state = [], np.inf, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        tot = 0.0
        for i in range(0, len(xt), batch):
            idx = perm[i:i + batch]
            xb = random_roll(xt[idx], g) if augment else xt[idx]
            xb, yb = xb.to(device), yt[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            lv = sum(loss_fn(model(xv[i:i + 512]), yv[i:i + 512]).item() * len(yv[i:i + 512])
                     for i in range(0, len(yv), 512)) / len(yv)
        hist.append((tot / len(xt), lv))
        if lv < best:
            best, best_state, best_ep = lv, copy.deepcopy(model.state_dict()), ep
    model.load_state_dict(best_state)
    return hist, best_ep, time.time() - t0
