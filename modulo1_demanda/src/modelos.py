"""Modelos de pronóstico del Módulo 1 (todos globales: una sola instancia para las 10 rutas) y su entrenamiento.

Modelo global: hay pocas series (10) con patrones compartidos (día de la semana, festivos, temporadas), así que un único
modelo con la ruta como entrada (embedding u one-hot) dispone de ~10 veces más muestras que uno por ruta y comparte la
estructura de calendario; la escala propia de cada ruta se absorbe dividiendo por s_r.

Todos los `predecir_*` devuelven (yhat, q90) en unidades originales con forma (n, H). Los modelos de referencia
(ingenuo, lineal, ETS) solo entregan yhat y su q90 se calibra con `calibrar_cuantil`.
"""
import copy
import warnings

import numpy as np
import torch
from scipy import linalg
from torch import nn
from torch.nn import functional as F

import datos_modelo as dm


# ----------------------------------------------------------------------------------------------------------------------
# Modelos de referencia
# ----------------------------------------------------------------------------------------------------------------------
def predecir_ingenuo(m, cfg):
    """ŷ[t+h] = y[t+h-7k], k = ceil(h/7): último valor observado (imputado si faltaba) del mismo día de la semana."""
    mu = cfg["muestras"]
    L, H, p = int(mu["ventana_dias"]), int(mu["horizonte"]), int(mu["paso_estacional"])
    assert L >= p, "la ventana debe cubrir al menos un periodo estacional"
    h = np.arange(1, H + 1)
    k = np.ceil(h / p).astype(int)
    pos = L - 1 - (p * k - h)                       # posición dentro de la ventana de t+h-p*k (<= t por construcción)
    assert (pos <= L - 1).all() and (pos >= 0).all()
    yhat = m.hist[:, pos, 0] * m.escala[:, None]
    return yhat.astype(np.float32)


def _ajustar_ridge(Z, Y, W, alpha, G_all):
    """Pesos Ridge ponderados por salida. Z incluye la columna de unos (sin penalizar). Y: (n, H), W: (n, H) en {0, 1}."""
    p = Z.shape[1]
    pen = alpha * np.eye(p)
    pen[-1, -1] = 0.0
    B = np.zeros((p, Y.shape[1]))
    for h in range(Y.shape[1]):
        malas = W[:, h] == 0
        G = G_all - Z[malas].T @ Z[malas]
        B[:, h] = linalg.cho_solve(linalg.cho_factor(G + pen), Z[~malas].T @ Y[~malas, h])
    return B


class Lineal:
    """Regresión Ridge multisalida (H salidas) sobre las mismas entradas aplanadas que el MLP + ruta en one-hot.

    Los objetivos enmascarados se excluyen por salida (mínimos cuadrados ponderados con peso 0), sin imputarlos.
    Las entradas se estandarizan con media y desviación del entrenamiento. ŷ se recorta a >= 0.
    """

    def __init__(self, alphas):
        self.alphas = list(alphas)
        self.alpha = None

    def _z(self, m, n_rutas):
        X = (dm.aplanar(m, n_rutas).astype(np.float64) - self.mu) / self.sd
        return np.hstack([X, np.ones((len(X), 1))])

    def ajustar(self, tr, va, n_rutas):
        X = dm.aplanar(tr, n_rutas).astype(np.float64)
        self.mu = X.mean(0)
        self.sd = np.where(X.std(0) > 1e-8, X.std(0), 1.0)
        Z = self._z(tr, n_rutas)
        Y = tr.y / tr.escala[:, None]
        W = tr.mask.astype(float)
        G_all = Z.T @ Z
        mejor, self.coefs, self.errores_val = np.inf, None, {}
        for a in self.alphas:
            B = _ajustar_ridge(Z, Y, W, a, G_all)
            yh = self._pred(va, n_rutas, B)
            err = float((np.abs(yh - va.y) / va.escala[:, None])[va.mask].mean())
            self.errores_val[a] = err
            if err < mejor:
                mejor, self.alpha, self.coefs = err, a, B
        return self

    def _pred(self, m, n_rutas, B):
        return np.maximum(self._z(m, n_rutas) @ B * m.escala[:, None], 0.0)

    def predecir(self, m, n_rutas):
        return self._pred(m, n_rutas, self.coefs).astype(np.float32)

    @property
    def n_parametros(self):
        return int(self.coefs.size)


def _ajustar_ets(tarea):
    """Un ajuste Holt-Winters. tarea = (serie, tendencia, amortiguada, estacionalidad, periodo, H). None si falla."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y, tend, amort, est, per, H = tarea
    if est == "mul" and (y <= 0).any():
        est = "add"                                  # la estacionalidad multiplicativa no admite ceros
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = ExponentialSmoothing(y, trend=tend, damped_trend=bool(amort) and tend is not None, seasonal=est,
                                       seasonal_periods=per, initialization_method="estimated")
            f = mod.fit().forecast(H)
        if not np.isfinite(f).all():
            return None
        return np.maximum(f, 0.0).astype(np.float32)
    except Exception:  # noqa: BLE001  (el ajuste puede no converger en series degeneradas)
        return None


def predecir_ets(datos, m, cfg):
    """Holt-Winters (statsmodels) por ruta y origen sobre los últimos N días disponibles hasta t (historia causal).

    La ventana se recorta en el último día de un mes incompleto. Si queda menos de `min_dias_historia`, o el ajuste falla,
    se usa el ingenuo estacional de esa muestra (se cuenta en `fallos`). Los ajustes se reparten en `ets.n_jobs` procesos.
    """
    ce = cfg["ets"]
    H, N, per = int(cfg["muestras"]["horizonte"]), int(ce["n_dias_historia"]), int(ce["periodo_estacional"])
    out = predecir_ingenuo(m, cfg)
    fallos, idx, tareas = 0, [], []
    for i in range(len(m)):
        r, t = int(m.ruta[i]), int(m.origen[i])
        inc = np.nonzero(datos.incompleto[max(0, t - N + 1):t + 1])[0]
        n_eff = N if len(inc) == 0 else N - 1 - inc[-1]
        if n_eff < int(ce["min_dias_historia"]):
            fallos += 1
            continue
        idx.append(i)
        tareas.append((dm.serie_causal(datos, r, t, n_eff), ce["tendencia"], ce["amortiguada"], ce["estacionalidad"], per, H))
    nj = int(ce["n_jobs"])
    if nj > 1 and len(tareas) > 200:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(nj) as ex:
            res = list(ex.map(_ajustar_ets, tareas, chunksize=50))
    else:
        res = [_ajustar_ets(x) for x in tareas]
    for i, f in zip(idx, res):
        if f is None:
            fallos += 1
        else:
            out[i] = f
    return out.astype(np.float32), fallos


def calibrar_cuantil(y, yhat, mask, ruta, n_rutas, bloques, tau):
    """Desfase del cuantil empírico: percentil `tau` de los residuos (y - ŷ) válidos por ruta y bloque de horizonte.

    Se calcula SOLO con validación. Devuelve matriz (n_rutas, n_bloques), con piso en 0 para garantizar q >= ŷ.
    """
    off = np.zeros((n_rutas, len(bloques)))
    for r in range(n_rutas):
        f = ruta == r
        for j, (a, b) in enumerate(bloques):
            res = (y[f][:, a - 1:b] - yhat[f][:, a - 1:b])[mask[f][:, a - 1:b]]
            off[r, j] = max(float(np.quantile(res, tau)), 0.0) if len(res) else 0.0
    return off


def aplicar_cuantil(yhat, ruta, off, bloques):
    """q90 = ŷ + desfase calibrado de cada (ruta, bloque de horizonte)."""
    H = yhat.shape[1]
    j = np.zeros(H, int)
    for k, (a, b) in enumerate(bloques):
        j[a - 1:b] = k
    return yhat + off[ruta][:, j]


# ----------------------------------------------------------------------------------------------------------------------
# Redes neuronales
# ----------------------------------------------------------------------------------------------------------------------
def a_tensores(m):
    """Convierte Muestras en tensores para las redes. El rezago anual va aparte para poder ocultarlo al entrenar."""
    return {
        "x": torch.from_numpy(dm.aplanar(m, incluir_lag=False)),                                   # (n, D) para el MLP
        "seq": torch.from_numpy(np.concatenate([m.hist, m.hist_cal], axis=2).astype(np.float32)),  # (n, L, 2+C) para la RNN
        "fut_cal": torch.from_numpy(m.fut_cal.astype(np.float32)),                                 # (n, H, C)
        "lag": torch.from_numpy(m.lag.astype(np.float32)),                                         # (n, H, 2)
        "ruta": torch.from_numpy(m.ruta.astype(np.int64)),
        "y": torch.from_numpy(m.y / m.escala[:, None]),                                            # objetivo escalado
        "mask": torch.from_numpy(m.mask),
        "s": torch.from_numpy(m.escala),
    }


def _capas_densas(entrada, n_capas, unidades, dropout, norm):
    capas, d = [], entrada
    for _ in range(n_capas):
        capas.append(nn.Linear(d, unidades))
        if norm == "layernorm":
            capas.append(nn.LayerNorm(unidades))
        elif norm == "batchnorm":
            capas.append(nn.BatchNorm1d(unidades))
        elif norm != "none":
            raise ValueError(f"normalizacion desconocida: {norm}")
        capas += [nn.ReLU(), nn.Dropout(dropout)]
        d = unidades
    return nn.Sequential(*capas), d


class MLP(nn.Module):
    """Entradas aplanadas + embedding de ruta -> capas densas -> 2H salidas (a: media, b: exceso del cuantil)."""

    def __init__(self, dim_entrada, n_rutas, H, c):
        super().__init__()
        self.H = H
        self.emb = nn.Embedding(n_rutas, int(c["dim_embedding_ruta"]))
        self.cuerpo, d = _capas_densas(dim_entrada + int(c["dim_embedding_ruta"]), int(c["n_capas"]), int(c["unidades"]),
                                       float(c["dropout"]), c["normalizacion"])
        self.salida = nn.Linear(d, 2 * H)

    def forward(self, b):
        lag = torch.cat([b["lag"][:, :, 0], b["lag"][:, :, 1]], dim=1)
        o = self.salida(self.cuerpo(torch.cat([b["x"], lag, self.emb(b["ruta"])], dim=1)))
        return o[:, :self.H], o[:, self.H:]


class RNN(nn.Module):
    """Codificador recurrente (GRU/LSTM) sobre la ventana + decodificador directo (no recursivo) para cada h = 1..H.

    Para cada h el decodificador (MLP compartido) recibe [estado final, h/H, calendario del día t+h, rezago anual y su
    bandera, embedding de ruta] y entrega 2 salidas (a, b).
    """

    def __init__(self, dim_seq, dim_fut, n_rutas, H, c):
        super().__init__()
        self.H = H
        celda = {"gru": nn.GRU, "lstm": nn.LSTM}[c["celda"]]
        nc = int(c["n_capas"])
        self.enc = celda(dim_seq, int(c["unidades"]), num_layers=nc, batch_first=True,
                         dropout=float(c["dropout"]) if nc > 1 else 0.0)
        self.emb = nn.Embedding(n_rutas, int(c["dim_embedding_ruta"]))
        self.dec, d = _capas_densas(int(c["unidades"]) + 1 + dim_fut + int(c["dim_embedding_ruta"]),
                                    int(c["decodificador_capas"]), int(c["decodificador_unidades"]), float(c["dropout"]), "none")
        self.salida = nn.Linear(d, 2)

    def forward(self, b):
        out, _ = self.enc(b["seq"])
        est = out[:, -1]                                                       # estado de la última capa en el día t
        B = est.shape[0]
        pos = (torch.arange(1, self.H + 1, dtype=torch.float32) / self.H).view(1, -1, 1).expand(B, -1, -1)
        e = self.emb(b["ruta"])
        fut = torch.cat([b["fut_cal"], b["lag"]], dim=2)
        z = torch.cat([est[:, None, :].expand(-1, self.H, -1), pos, fut, e[:, None, :].expand(-1, self.H, -1)], dim=2)
        o = self.salida(self.dec(z))                                           # (B, H, 2)
        return o[..., 0], o[..., 1]


def construir_red(modelo, cfg, tr_tensores, n_rutas):
    H = int(cfg["muestras"]["horizonte"])
    if modelo == "mlp":
        return MLP(tr_tensores["x"].shape[1] + 2 * H, n_rutas, H, cfg["mlp"])
    if modelo == "rnn":
        return RNN(tr_tensores["seq"].shape[2], tr_tensores["fut_cal"].shape[2] + 2, n_rutas, H, cfg["rnn"])
    raise ValueError(modelo)


def salidas_escaladas(a, b):
    """μ̃ = softplus(a) y q̃ = μ̃ + softplus(b) en unidades de s_r (μ = s_r·μ̃; garantiza q ≥ μ)."""
    mu = F.softplus(a)
    return mu, mu + F.softplus(b)


def perdida(mu, q, y, mask, cp):
    """Pérdida total sobre objetivos válidos (todo en unidades de s_r).

    puntual = poisson: media de (μ - y·log μ)/s_r  (en unidades de s_r: μ̃ - ỹ·log μ̃; el término constante -ỹ·log s_r se omite)
    puntual = mse:     media de (μ̃ - ỹ)²
    + λ · pinball_τ(ỹ, q̃).
    """
    w = mask.float()
    nv = w.sum().clamp_min(1.0)
    if cp["puntual"] == "poisson":
        lp = mu - y * torch.log(mu + float(cp["epsilon_log"]))
    elif cp["puntual"] == "mse":
        lp = (mu - y) ** 2
    else:
        raise ValueError(f"perdida.puntual desconocida: {cp['puntual']}")
    tau = float(cp["cuantil"])
    e = y - q
    pin = torch.maximum(tau * e, (tau - 1.0) * e)
    return ((lp + float(cp["lambda_cuantil"]) * pin) * w).sum() / nv


def _lote(t, idx):
    return {k: v[idx] for k, v in t.items()}


@torch.no_grad()
def _perdida_conjunto(red, t, cp, tam=1024):
    red.eval()
    tot, nv = 0.0, 0.0
    for i in range(0, len(t["ruta"]), tam):
        b = _lote(t, slice(i, i + tam))
        mu, q = salidas_escaladas(*red(b))
        n = float(b["mask"].sum())
        tot += perdida(mu, q, b["y"], b["mask"], cp).item() * n
        nv += n
    return tot / max(nv, 1.0)


def entrenar_red(red, tr, va, cfg, semilla, prefijo=""):
    """Entrena con parada temprana por pérdida de validación y restaura los mejores pesos.

    `va` puede ser un subconjunto de la validación (cfg[modelo].paso_validacion_epoca) solo para la parada temprana.
    Si entrenamiento.log_cada_epocas > 0 escribe (con flush) una línea de avance cada tantas épocas.

    Devuelve la historia {perdida_entrenamiento, perdida_validacion, epoca_elegida (1-based), epocas_ejecutadas}.
    """
    ce, cp = cfg["entrenamiento"], cfg["perdida"]
    Opt = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[ce["optimizador"]]
    opt = Opt(red.parameters(), lr=float(ce["lr"]), weight_decay=float(ce["weight_decay"]))
    g = torch.Generator().manual_seed(int(semilla))
    n, bs = len(tr["ruta"]), int(ce["batch"])
    p_ocultar = float(ce["prob_ocultar_rezago_anual"])
    log_cada = int(ce.get("log_cada_epocas", 0))
    hist = {"perdida_entrenamiento": [], "perdida_validacion": []}
    mejor, mejor_ep, estado, sin_mejora = np.inf, 0, copy.deepcopy(red.state_dict()), 0
    for ep in range(int(ce["epocas_max"])):
        red.train()
        perm = torch.randperm(n, generator=g)
        tot, nv = 0.0, 0.0
        for i in range(0, n, bs):
            b = _lote(tr, perm[i:i + bs])
            if p_ocultar > 0:
                # Oculta al azar el rezago anual de cada muestra (valor 0 y bandera 0): evita que la bandera de
                # disponibilidad sirva de pista del año (en 2025 nunca hay rezago, en entrenamiento casi siempre sí)
                oculto = torch.rand(b["lag"].shape[0], generator=g) < p_ocultar
                b["lag"] = b["lag"] * (~oculto).float()[:, None, None]
            if b["ruta"].shape[0] < 2:      # BatchNorm no admite lotes de una sola muestra
                continue
            mu, q = salidas_escaladas(*red(b))
            loss = perdida(mu, q, b["y"], b["mask"], cp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if ce["recorte_gradiente"] is not None:
                nn.utils.clip_grad_norm_(red.parameters(), float(ce["recorte_gradiente"]))
            opt.step()
            k = float(b["mask"].sum())
            tot += loss.item() * k
            nv += k
        hist["perdida_entrenamiento"].append(tot / max(nv, 1.0))
        pv = _perdida_conjunto(red, va, cp)
        hist["perdida_validacion"].append(pv)
        if log_cada > 0 and (ep + 1) % log_cada == 0:
            print(f"    [{prefijo}] época {ep + 1}: entrenamiento {hist['perdida_entrenamiento'][-1]:.4f}, "
                  f"validación {pv:.4f} (mejor {min(mejor, pv):.4f})", flush=True)
        if pv < mejor - float(ce["mejora_minima"]):
            mejor, mejor_ep, sin_mejora = pv, ep + 1, 0
            estado = copy.deepcopy(red.state_dict())
        else:
            sin_mejora += 1
            if sin_mejora >= int(ce["paciencia"]):
                break
    red.load_state_dict(estado)
    hist["epoca_elegida"] = mejor_ep
    hist["epocas_ejecutadas"] = len(hist["perdida_validacion"])
    return hist


@torch.no_grad()
def predecir_red(red, t, tam=1024):
    """(μ, q90) en unidades originales, shape (n, H)."""
    red.eval()
    mus, qs = [], []
    for i in range(0, len(t["ruta"]), tam):
        b = _lote(t, slice(i, i + tam))
        mu, q = salidas_escaladas(*red(b))
        s = b["s"][:, None]
        mus.append((mu * s).numpy())
        qs.append((q * s).numpy())
    return np.concatenate(mus), np.concatenate(qs)
