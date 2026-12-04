"""
baselines.py  --  Semana 9, jueves 8 oct (lineas base que el modelo debe superar)

Reglas triviales que NO miran la imagen, evaluadas sobre dev (el test no se toca). No requieren entrenamiento,
asi que se evaluan directamente sobre las 381 lesiones de dev, con IC 95 % por participante:
  1. mayoritario        : todo benigno (la exactitud parece alta por el desbalance, pero detecta 0 malignos)
  2. regla_tipo         : calcificacion -> maligno, masa -> benigno
  3. regla_tipo_inversa : (control) masa -> maligno
El baseline "modelo sin preentrenamiento" se obtiene con: entrenar_cv.py --nombre exp_sin_imagenet --pesos none
Salida: baselines.csv
Uso:  python3 baselines.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from metricas import metricas_umbral, ic_bootstrap_por_grupo


def main():
    s = pd.read_csv('split_lesiones.csv')
    d = s[s.conjunto == 'dev'].copy()
    y = (d.label == 'MALIGNO').astype(int).values
    g = d.participante.values
    reglas = {
        'mayoritario (todo benigno)': np.zeros(len(d)),
        'regla_tipo (calcificacion -> maligno)': (d.tipo_lesion == 'CALCIFICACION').astype(float).values,
        'regla_tipo_inversa (masa -> maligno, control)': (d.tipo_lesion == 'MASA').astype(float).values,
    }
    filas = []
    for nombre, pred in reglas.items():
        r = metricas_umbral(y, pred, 0.5)
        fila = {'baseline': nombre, 'exactitud': r['exactitud'], 'sensibilidad': r['sensibilidad'],
                'especificidad': r['especificidad'], 'f1': r['f1'],
                'auc': roc_auc_score(y, pred) if len(np.unique(pred)) > 1 else 0.5}
        for clave in ('sensibilidad', 'especificidad'):
            lo, hi = ic_bootstrap_por_grupo(y, pred, g, lambda yy, pp, c=clave: metricas_umbral(yy, pp, 0.5)[c], 1000)
            fila[f'{clave}_ic95'] = f'{lo:.3f}-{hi:.3f}'
        filas.append(fila)
    t = pd.DataFrame(filas)
    print(f'Dev: {len(d)} lesiones, {int(y.sum())} malignas ({100 * y.mean():.1f} %)\n')
    with pd.option_context('display.float_format', '{:.3f}'.format, 'display.width', 220):
        print(t.to_string(index=False))
    t.to_csv('baselines.csv', index=False)
    print('\nGuardado: baselines.csv')


if __name__ == '__main__':
    main()