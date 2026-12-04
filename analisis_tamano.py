"""
analisis_tamano.py  --  ¿El modelo "ve" la lesion o solo detecta su TAMAÑO?

Todos los recortes se reescalan a 380x380, pero una lesion grande se REDUCE y una pequeña se AMPLIA; eso deja una
huella de nitidez que correlaciona con el tamaño real (lado_px), y el tamaño de la lesion ya predice malignidad
(AUC ~0.72 solo). Este analisis compara las predicciones del modelo contra el tamaño:
  1. AUC del tamaño solo, en las mismas lesiones.
  2. Correlacion de Spearman entre la probabilidad del modelo y el tamaño (global y por tipo).
  3. AUC del modelo DENTRO de terciles de tamaño: si sigue por encima de 0.5 con el tamaño casi constante,
     el modelo aporta mas que el tamaño.
Uso:  python3 analisis_tamano.py --nombre exp_base
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nombre', default='exp_base')
    ap.add_argument('--salida', default='resultados')
    ap.add_argument('--split', default='split_lesiones.csv')
    ap.add_argument('--log', default='recortes_log.csv')
    a, _ = ap.parse_known_args()

    o = pd.read_csv(Path(a.salida) / a.nombre / 'oof_predicciones.csv')
    s = pd.read_csv(a.split)[['lesion_id', 'tipo_lesion']]
    l = pd.read_csv(a.log)[['lesion_id', 'lado_px']]
    d = o.merge(s, on='lesion_id').merge(l, on='lesion_id')
    d['log_lado'] = np.log(d['lado_px'])
    print(f'{a.nombre}: {len(d)} lesiones, {int(d.y.sum())} malignas\n')
    print(f'AUC del modelo: {roc_auc_score(d.y, d.prob):.3f} | AUC del tamaño solo (lado en px): {roc_auc_score(d.y, d.log_lado):.3f}')
    r, p = spearmanr(d.prob, d.log_lado)
    print(f'Spearman(probabilidad del modelo, tamaño): {r:.2f} (p={p:.1e})')
    for tipo, x in d.groupby('tipo_lesion'):
        rr, _ = spearmanr(x.prob, x.log_lado)
        print(f'   {tipo}: Spearman {rr:.2f} | AUC modelo {roc_auc_score(x.y, x.prob):.3f} | AUC tamaño {roc_auc_score(x.y, x.log_lado):.3f}')

    d['tercil'] = pd.qcut(d['log_lado'], 3, labels=['pequeñas', 'medianas', 'grandes'])
    print('\nAUC del modelo dentro de terciles de tamaño (el tamaño es casi constante dentro de cada grupo):')
    for t, x in d.groupby('tercil', observed=True):
        if x.y.sum() >= 5 and (1 - x.y).sum() >= 5:
            print(f'   {t:>9}: lado {int(x.lado_px.min())}-{int(x.lado_px.max())} px | n={len(x)} ({int(x.y.sum())} malignas) | '
                  f'AUC modelo {roc_auc_score(x.y, x.prob):.3f}')
        else:
            print(f'   {t:>9}: n={len(x)} ({int(x.y.sum())} malignas): muy pocos casos para calcular el AUC')
    print('\nLectura: si el AUC dentro de los terciles es claramente > 0.5, el modelo aporta mas que el tamaño; si cae a ~0.5,\n'
          'la mayor parte de su desempeño podria deberse al tamaño de la lesion (via la huella de reescalado).')


if __name__ == '__main__':
    main()