"""
comparar_experimentos.py  --  ¿La diferencia entre dos experimentos es real o es ruido?

Compara el AUC fuera de fold de un experimento BASE contra otros, sobre las MISMAS lesiones, con bootstrap
PAREADO por participante (se remuestrean personas completas y se evaluan ambos modelos en la misma muestra).
Si el IC 95 % de la diferencia (otro - base) incluye 0, no hay evidencia de que uno sea mejor que el otro.

Uso:  python3 comparar_experimentos.py --base exp_base --otros exp_sin_ajuste_fino exp_multicapa exp_multicapa_por_tipo
Salida: comparaciones.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def cargar(nombre, salida, split):
    o = pd.read_csv(Path(salida) / nombre / 'oof_predicciones.csv')[['lesion_id', 'y', 'prob']]
    return o.merge(split[['lesion_id', 'participante']], on='lesion_id')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='exp_base')
    ap.add_argument('--otros', nargs='+', required=True)
    ap.add_argument('--salida', default='resultados')
    ap.add_argument('--split', default='split_lesiones.csv')
    ap.add_argument('--bootstrap', type=int, default=2000)
    a, _ = ap.parse_known_args()

    split = pd.read_csv(a.split)
    b = cargar(a.base, a.salida, split).rename(columns={'prob': 'p_base'})
    filas = []
    rng = np.random.default_rng(42)
    for nombre in a.otros:
        o = cargar(nombre, a.salida, split)[['lesion_id', 'prob']].rename(columns={'prob': 'p_otro'})
        d = b.merge(o, on='lesion_id')
        y, pb, po, g = d.y.values, d.p_base.values, d.p_otro.values, d.participante.values
        ids = np.unique(g)
        idx = {i: np.where(g == i)[0] for i in ids}
        difs = []
        for _ in range(a.bootstrap):
            ind = np.concatenate([idx[i] for i in rng.choice(ids, len(ids), replace=True)])
            if y[ind].min() == y[ind].max():
                continue
            difs.append(roc_auc_score(y[ind], po[ind]) - roc_auc_score(y[ind], pb[ind]))
        lo, hi = np.percentile(difs, [2.5, 97.5])
        da = roc_auc_score(y, po) - roc_auc_score(y, pb)
        veredicto = 'mejor' if lo > 0 else ('peor' if hi < 0 else 'sin diferencia demostrable')
        filas.append({'otro': nombre, 'lesiones': len(d), 'auc_base': roc_auc_score(y, pb), 'auc_otro': roc_auc_score(y, po),
                      'diferencia': da, 'ic95_bajo': lo, 'ic95_alto': hi, 'veredicto': veredicto})
    t = pd.DataFrame(filas)
    print(f'Base: {a.base}  (diferencia = AUC otro - AUC base; bootstrap pareado por participante, n={a.bootstrap})\n')
    with pd.option_context('display.float_format', '{:.3f}'.format, 'display.width', 200):
        print(t.to_string(index=False))
    t.to_csv('comparaciones.csv', index=False)
    print('\nGuardado: comparaciones.csv')


if __name__ == '__main__':
    main()