"""
clasificar_caracteristicas.py  --  Plan B sin GPU: clasificador sobre las caracteristicas de EfficientNet-B4

Para cada fold de dev: se entrena una regresion logistica (regularizada, con pesos de clase) con los demas
folds y se predice el fold. El parametro de regularizacion C se elige DENTRO del entrenamiento (validacion
cruzada interna agrupada por participante), nunca con el fold que se reporta. Genera el mismo formato que
entrenar_cv.py, asi que evaluar_oof.py funciona igual:
    python3 clasificar_caracteristicas.py --nombre exp_caracteristicas
    python3 evaluar_oof.py --nombre exp_caracteristicas
Corre en cualquier computadora (solo scikit-learn). No usa el test.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEMILLA = 42
warnings.filterwarnings('ignore', category=FutureWarning)      # avisos de versiones futuras de scikit-learn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nombre', default='exp_caracteristicas')
    ap.add_argument('--npz', default='caracteristicas_dev.npz')
    ap.add_argument('--split', default='split_lesiones.csv')
    ap.add_argument('--salida', default='resultados')
    ap.add_argument('--por-tipo', action='store_true', help='un clasificador distinto para masas y para calcificaciones')
    ap.add_argument('--agregar-tipo', action='store_true', help='agrega el tipo de lesion como variable (dato clinico, no de la imagen)')
    a, _ = ap.parse_known_args()

    z = np.load(a.npz, allow_pickle=True)
    d = pd.DataFrame({'lesion_id': z['lesion_id'], 'y': z['y']})
    s = pd.read_csv(a.split)[['lesion_id', 'participante', 'fold', 'conjunto', 'tipo_lesion']]
    d = d.merge(s, on='lesion_id')
    assert (d['conjunto'] == 'dev').all(), 'Solo se admiten lesiones de dev'
    X = z['X']
    if a.agregar_tipo:
        X = np.column_stack([X, (d['tipo_lesion'] == 'CALCIFICACION').astype(float).values])
    out = Path(a.salida) / a.nombre
    out.mkdir(parents=True, exist_ok=True)

    Cs = np.logspace(-5, -1, 9)
    oof = []

    def ajustar_y_predecir(Xtr, ytr, gtr, Xva):
        interno = list(GroupKFold(n_splits=4).split(Xtr, ytr, gtr))          # CV interna agrupada por persona
        clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
            Cs=Cs, cv=interno, scoring='roc_auc', class_weight='balanced', max_iter=2000, random_state=SEMILLA))
        clf.fit(Xtr, ytr)
        return clf.predict_proba(Xva)[:, 1], float(np.ravel(clf[-1].C_)[0])

    for k in sorted(d['fold'].unique()):
        tr, va = (d['fold'] != k).values, (d['fold'] == k).values
        prob = np.zeros(va.sum())
        Cs_elegidos = []
        grupos_tipo = [None] if not a.por_tipo else sorted(d['tipo_lesion'].unique())
        for tipo in grupos_tipo:
            mtr = tr if tipo is None else tr & (d['tipo_lesion'] == tipo).values
            mva = va if tipo is None else va & (d['tipo_lesion'] == tipo).values
            if mva.sum() == 0:
                continue
            p, C = ajustar_y_predecir(X[mtr], d.loc[mtr, 'y'].values, d.loc[mtr, 'participante'].values, X[mva])
            prob[(mva[va])] = p
            Cs_elegidos.append(C)
        yv = d.loc[va, 'y'].values
        print(f'Fold {k}: AUC en validacion {roc_auc_score(yv, prob):.3f} | C elegido(s) '
              f'{", ".join(f"{c:.0e}" for c in Cs_elegidos)} | {int(yv.sum())} malignas de {len(yv)}', flush=True)
        oof.append(pd.DataFrame({'lesion_id': d.loc[va, 'lesion_id'].values, 'fold': k, 'y': yv, 'prob': prob}))

    o = pd.concat(oof)
    o.to_csv(out / 'oof_predicciones.csv', index=False)
    (out / 'config.json').write_text(json.dumps({'metodo': 'extraccion de caracteristicas EfficientNet-B4 + regresion logistica', 'por_tipo': a.por_tipo, 'agregar_tipo': a.agregar_tipo,
                                                  'Cs': Cs.tolist(), 'semilla': SEMILLA, 'npz': a.npz}, indent=2))
    print(f'\nAUC global fuera de fold ({len(o)} lesiones): {roc_auc_score(o.y, o.prob):.3f}')
    print(f'Siguiente: python3 evaluar_oof.py --nombre {a.nombre}')


if __name__ == '__main__':
    sys.exit(main())