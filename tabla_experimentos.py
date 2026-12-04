"""
tabla_experimentos.py  --  Tabla unica de TODOS los experimentos (evidencia del 70 %)

Recorre resultados/*/oof_predicciones.csv y calcula, para cada experimento con >= --min-lesiones lesiones:
AUC-ROC global y por tipo de lesion (IC 95 % bootstrap por participante), sensibilidad y especificidad con umbral 0.5,
especificidad cuando se exige sensibilidad >= 85 % (umbral elegido en las mismas predicciones: OPTIMISTA), y la
correlacion de Spearman entre la probabilidad y el tamaño de la lesion. Añade los baselines que no miran la imagen.
Uso:  python3 tabla_experimentos.py
Salida: tabla_experimentos.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from metricas import metricas_umbral, umbral_para_sensibilidad, ic_bootstrap_por_grupo


def auc_ic(y, p, g, n):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    lo, hi = ic_bootstrap_por_grupo(y, p, g, roc_auc_score, n)
    return roc_auc_score(y, p), lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--salida', default='resultados')
    ap.add_argument('--split', default='split_lesiones.csv')
    ap.add_argument('--log', default='recortes_log.csv')
    ap.add_argument('--min-lesiones', type=int, default=300)
    ap.add_argument('--bootstrap', type=int, default=1000)
    a, _ = ap.parse_known_args()

    s = pd.read_csv(a.split)[['lesion_id', 'participante', 'tipo_lesion', 'conjunto']]
    lado = pd.read_csv(a.log)[['lesion_id', 'lado_px']]
    lado['log_lado'] = np.log(lado['lado_px'])
    filas = []

    def fila(nombre, d, col_prob, notas=''):
        y, p, g = d.y.values, d[col_prob].values, d.participante.values
        r = {'experimento': nombre, 'lesiones': len(d)}
        r['auc'], r['auc_ic_bajo'], r['auc_ic_alto'] = auc_ic(y, p, g, a.bootstrap)
        for tipo, abrev in (('CALCIFICACION', 'calc'), ('MASA', 'masa')):
            x = d[d.tipo_lesion == tipo]
            r[f'auc_{abrev}'], r[f'auc_{abrev}_ic_bajo'], r[f'auc_{abrev}_ic_alto'] = auc_ic(x.y.values, x[col_prob].values, x.participante.values, a.bootstrap)
        return r

    for carpeta in sorted(Path(a.salida).iterdir()):
        f = carpeta / 'oof_predicciones.csv'
        if not f.exists():
            continue
        o = pd.read_csv(f)
        if len(o) < a.min_lesiones:
            print(f'(se omite {carpeta.name}: solo {len(o)} lesiones)')
            continue
        d = o.merge(s, on='lesion_id').merge(lado, on='lesion_id')
        r = fila(carpeta.name, d, 'prob')
        m5 = metricas_umbral(d.y, d.prob, 0.5)
        r['sens_0.5'], r['esp_0.5'] = m5['sensibilidad'], m5['especificidad']
        u = umbral_para_sensibilidad(d.y, d.prob, 0.85)
        r['esp_con_sens85_optimista'] = metricas_umbral(d.y, d.prob, u)['especificidad']
        r['spearman_con_tamano'] = spearmanr(d.prob, d.log_lado)[0]
        filas.append(r)

    # baselines que NO miran la imagen (sobre dev)
    dev = s[s.conjunto == 'dev'].merge(pd.read_csv(a.split)[['lesion_id', 'label']], on='lesion_id').merge(lado, on='lesion_id')
    dev['y'] = (dev.label == 'MALIGNO').astype(int)
    dev['p_tipo'] = (dev.tipo_lesion == 'CALCIFICACION').astype(float)
    for nombre, col in (('BASELINE regla por tipo', 'p_tipo'), ('BASELINE tamaño de la lesion', 'log_lado')):
        r = fila(nombre, dev, col)
        filas.append(r)

    t = pd.DataFrame(filas)
    t.to_csv('tabla_experimentos.csv', index=False)
    mostrar = t[['experimento', 'lesiones', 'auc', 'auc_ic_bajo', 'auc_ic_alto', 'auc_calc', 'auc_masa',
                 'sens_0.5', 'esp_0.5', 'esp_con_sens85_optimista', 'spearman_con_tamano']]
    with pd.option_context('display.float_format', '{:.3f}'.format, 'display.width', 250, 'display.max_columns', 30):
        print(mostrar.to_string(index=False))
    print('\nGuardado: tabla_experimentos.csv')


if __name__ == '__main__':
    main()