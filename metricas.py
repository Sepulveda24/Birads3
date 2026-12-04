"""
metricas.py  --  Semana 9 (protocolo de experimentos): metricas, intervalos de confianza y umbrales

Funciones usadas por baselines.py, evaluar_oof.py y la semana 10.
Los intervalos de confianza se calculan con bootstrap POR PARTICIPANTE (se remuestrean personas completas,
no lesiones sueltas), porque las lesiones de una misma persona no son independientes.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def metricas_umbral(y, p, umbral=0.5):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= umbral).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    div = lambda a, b: a / b if b else float('nan')
    return {'umbral': float(umbral), 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
            'sensibilidad': div(tp, tp + fn), 'especificidad': div(tn, tn + fp),
            'vpp': div(tp, tp + fp), 'vpn': div(tn, tn + fn),
            'exactitud': div(tp + tn, len(y)), 'f1': div(2 * tp, 2 * tp + fp + fn)}


def vpp_vpn_ajustados(sens, esp, prevalencia=0.02):
    """Valores predictivos si la prevalencia fuera la clinica (p. ej. 2 %). Sensibilidad y especificidad no cambian."""
    div = lambda a, b: a / b if b else float('nan')       # p. ej. sens=0 y esp=1: nadie es positivo, VPP indefinido
    vpp = div(sens * prevalencia, sens * prevalencia + (1 - esp) * (1 - prevalencia))
    vpn = div(esp * (1 - prevalencia), esp * (1 - prevalencia) + (1 - sens) * prevalencia)
    return vpp, vpn


def umbral_para_sensibilidad(y, p, objetivo=0.85):
    """El MAYOR umbral cuya sensibilidad es >= objetivo (el que conserva mas especificidad)."""
    y, p = np.asarray(y).astype(int), np.asarray(p)
    for u in np.unique(p)[::-1]:
        if metricas_umbral(y, p, u)['sensibilidad'] >= objetivo:
            return float(u)
    return float(p.min())


def ic_bootstrap_por_grupo(y, p, grupos, funcion, n=1000, semilla=42):
    """IC 95 % (percentiles) de funcion(y, p) remuestreando grupos (participantes) completos."""
    y, p, g = np.asarray(y), np.asarray(p), np.asarray(grupos)
    ids = np.unique(g)
    idx = {i: np.where(g == i)[0] for i in ids}
    rng = np.random.default_rng(semilla)
    vals = []
    for _ in range(n):
        sel = rng.choice(ids, len(ids), replace=True)
        ind = np.concatenate([idx[i] for i in sel])
        if y[ind].min() == y[ind].max():
            continue
        v = funcion(y[ind], p[ind])
        if v == v:
            vals.append(v)
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (float('nan'), float('nan'))


def auc_con_ic(y, p, grupos, n=1000):
    return roc_auc_score(y, p), ic_bootstrap_por_grupo(y, p, grupos, roc_auc_score, n)