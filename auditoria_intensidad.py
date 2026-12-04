"""
auditoria_intensidad.py  --  la ventaja de 'sin_percentil' ¿viene de la lesion o de un atajo de BRILLO?   (solo desarrollo, sin GPU)

Por que: el percentil 1-99 iguala el brillo entre imagenes; min-max lo CONSERVA, y ese brillo depende de la pelicula, el escaner y
la exposicion (ya viste que las dimensiones de la mamografia predicen la malignidad con AUC 0.63: hay efecto de lote). Si estadisticas
simples de brillo del recorte, sin ningun modelo, ya predicen la malignidad MEJOR con min-max que con percentil, la ventaja del
modelo puede ser un atajo y no mejor informacion de la lesion.

Para cada variante calcula, sobre los recortes de data/recortes_abl_<v> de las lesiones de DESARROLLO:
  - AUC de cada estadistico por separado (orientado al signo que da AUC >= 0.5), con IC por participante;
  - AUC de una regresion logistica con todos ellos, con los mismos 5 folds por participante (fuera de fold).
Uso:  python3 auditoria_intensidad.py                       # compara completo y sin_percentil
      python3 auditoria_intensidad.py --variantes completo sin_percentil minimo percentil_tejido
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from prueba_unica import auc, ic_percentil, remuestras      # noqa: E402

NOMBRES = ['media', 'desv_est', 'p05', 'mediana', 'p95', 'p99', 'frac_saturada', 'frac_oscura']


def estadisticos(ruta):
    a = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if a is None:
        sys.exit(f'No encuentro {ruta}')
    x = a.astype(np.float64).ravel()
    p05, med, p95, p99 = np.percentile(x, [5, 50, 95, 99])
    return [x.mean(), x.std(), p05, med, p95, p99, float((x >= 65000).mean()), float((x <= 650).mean())]


def tabla_variante(v, dev):
    X = np.array([estadisticos(Path(f'data/recortes_abl_{v}') / f'{i}.png') for i in dev.lesion_id])
    return pd.DataFrame(X, columns=NOMBRES, index=dev.lesion_id.values)


def auc_combinado(X, y, folds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    p = np.zeros(len(y))
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        p[va] = m.predict_proba(sc.transform(X[va]))[:, 1]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variantes', nargs='+', default=['completo', 'sin_percentil'])
    ap.add_argument('--split', default='split_lesiones.csv')
    a = ap.parse_args()
    sp = pd.read_csv(a.split)
    dev = sp[sp.conjunto == 'dev'].reset_index(drop=True)
    y, part, folds = (dev.label == 'MALIGNO').astype(int).values, dev.participante.values, dev.fold.values
    rng = np.random.default_rng(42)
    idxs = list(remuestras(part, 2000, rng))
    filas, comb = [], []
    for v in a.variantes:
        T = tabla_variante(v, dev)
        for c in NOMBRES:
            s = T[c].values
            signo = 1 if auc(y, s) >= 0.5 else -1
            lo, hi = ic_percentil([auc(y[i], signo * s[i]) for i in idxs])
            filas.append({'variante': v, 'estadistico': c, 'auc': round(max(auc(y, s), 1 - auc(y, s)), 3), 'ic_bajo': round(lo, 3), 'ic_alto': round(hi, 3)})
        p = auc_combinado(T.values, y, folds)
        lo, hi = ic_percentil([auc(y[i], p[i]) for i in idxs])
        comb.append({'variante': v, 'auc_combinado': round(auc(y, p), 3), 'ic_bajo': round(lo, 3), 'ic_alto': round(hi, 3)})
    r = pd.DataFrame(filas)
    pd.set_option('display.width', 200)
    print(f'{len(dev)} lesiones de desarrollo ({int(y.sum())} malignas). AUC de cada estadistico de brillo del recorte, SIN modelo:\n')
    print(r.pivot(index='estadistico', columns='variante', values='auc').reindex(NOMBRES)[a.variantes].to_string())
    print('\nRegresion logistica con los 8 estadisticos (fuera de fold, mismos folds por participante):')
    print(pd.DataFrame(comb).to_string(index=False))
    r.to_csv('auditoria_intensidad.csv', index=False)
    print('\nCOMO LEERLO: si con sin_percentil el AUC combinado (o el de algun estadistico) es claramente mayor que con completo y se acerca al ~0.6-0.7 '
          'del modelo, la ventaja puede ser un atajo de brillo. Si todos quedan cerca de 0.5-0.6 y parecidos entre variantes, el brillo por si solo no la explica.')


if __name__ == '__main__':
    main()
