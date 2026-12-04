"""
comparar_pareado.py  --  bootstrap PAREADO por participante entre experimentos (criterio fijado de antemano)

Para cada par A:B calcula  diferencia = AUC(A) - AUC(B)  sobre las MISMAS lesiones fuera de fold, global y por tipo.
Remuestrea PARTICIPANTES completas (con todas sus lesiones) y evalua A y B en la misma remuestra, por eso es pareado.
Regla preregistrada: el preentrenamiento "mejora" si el IC 95 % de (preentrenado - escala fija con ImageNet) excluye el 0.

Uso (desde ~/birads3_project):
  python3 comparar_pareado.py
  python3 comparar_pareado.py --pares exp_preentrenado_fijo:exp_escala_fija --n 10000
Por defecto compara:
  exp_preentrenado_fijo : exp_escala_fija     <- el criterio preregistrado (efecto del preentrenamiento)
  exp_escala_fija       : exp_base_repro      <- efecto de quitar la pista del tamano (escala variable -> fija)
  exp_preentrenado_fijo : exp_base_repro      <- preentrenado y escala fija contra el principal
Salida: comparaciones_pareadas.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

PARES = ['exp_preentrenado_fijo:exp_escala_fija', 'exp_escala_fija:exp_base_repro', 'exp_preentrenado_fijo:exp_base_repro']


def auc(y, p):
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def tabla_lesiones(split, tipos):
    t = pd.read_csv(split)
    if 'participante' not in t.columns:
        sys.exit(f'{split} no tiene la columna "participante": {list(t.columns)}')
    col = next((c for c in ('tipo_lesion', 'tipo') if c in t.columns), None)
    if col is None and Path(tipos).exists():
        u = pd.read_csv(tipos)
        col = next((c for c in ('tipo_lesion', 'tipo') if c in u.columns), None)
        if col:
            t = t.merge(u[['lesion_id', col]], on='lesion_id', how='left')
    if col is None:
        sys.exit(f'No encuentro el tipo de lesion en {split} ni en {tipos}. Columnas de {split}: {list(t.columns)}')
    return t[['lesion_id', 'participante', col]].rename(columns={col: 'tipo'})


def comparar(a, b, base, n, carpeta, rng):
    oa = pd.read_csv(Path(carpeta) / a / 'oof_predicciones.csv')[['lesion_id', 'y', 'prob']]
    ob = pd.read_csv(Path(carpeta) / b / 'oof_predicciones.csv')[['lesion_id', 'y', 'prob']]
    d = oa.merge(ob, on='lesion_id', suffixes=('_a', '_b')).merge(base, on='lesion_id')
    if len(d) == 0 or (d.y_a != d.y_b).any():
        sys.exit(f'{a} y {b} no comparten lesiones o tienen etiquetas distintas')
    y, pa, pb = d.y_a.values.astype(int), d.prob_a.values, d.prob_b.values
    grupos = {'GLOBAL': np.ones(len(d), bool)} | {str(t): (d.tipo == t).values for t in sorted(d.tipo.unique())}
    ups = d.participante.unique()
    filas = {u: np.where(d.participante.values == u)[0] for u in ups}
    dif = {g: [] for g in grupos}
    for _ in range(n):
        idx = np.concatenate([filas[u] for u in rng.choice(ups, len(ups))])
        for g, m in grupos.items():
            mm = m[idx]
            v = auc(y[idx][mm], pa[idx][mm]) - auc(y[idx][mm], pb[idx][mm])
            if not np.isnan(v):
                dif[g].append(v)
    out = []
    for g, m in grupos.items():
        est = auc(y[m], pa[m]) - auc(y[m], pb[m])
        x = np.array(dif[g])
        lo, hi = np.percentile(x, [2.5, 97.5])
        out.append({'A': a, 'B': b, 'grupo': g, 'n_lesiones': int(m.sum()), 'auc_A': round(auc(y[m], pa[m]), 3),
                    'auc_B': round(auc(y[m], pb[m]), 3), 'diferencia': round(est, 3), 'ic95_bajo': round(lo, 3),
                    'ic95_alto': round(hi, 3), 'excluye_0': bool(lo > 0 or hi < 0),
                    'prop_remuestras_dif<=0': round(float((x <= 0).mean()), 3)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pares', nargs='+', default=PARES, help='A:B  (diferencia = AUC(A) - AUC(B))')
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--carpeta', default='resultados')
    ap.add_argument('--split', default='split_lesiones.csv')
    ap.add_argument('--tipos', default='birads3_lesiones.csv')
    ap.add_argument('--semilla', type=int, default=42)
    a = ap.parse_args()
    base = tabla_lesiones(a.split, a.tipos)
    rng = np.random.default_rng(a.semilla)
    filas = []
    for par in a.pares:
        x, z = par.split(':')
        filas += comparar(x, z, base, a.n, a.carpeta, rng)
    r = pd.DataFrame(filas)
    r.to_csv('comparaciones_pareadas.csv', index=False)
    pd.set_option('display.width', 200)
    print(r.drop(columns=['B']).to_string(index=False))
    print(f'\n{a.n} remuestras de participantes (semilla {a.semilla}). "excluye_0 = True" significa diferencia demostrable.')


if __name__ == '__main__':
    main()
