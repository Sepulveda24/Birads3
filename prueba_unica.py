"""
prueba_unica.py  --  congelar los modelos y evaluarlos UNA SOLA VEZ en el conjunto de prueba (96 lesiones)

  python3 prueba_unica.py congelar                       # HOY: no toca la prueba
  python3 prueba_unica.py evaluar --confirmo-corte-80    # solo cuando ya no vayas a cambiar nada

congelar -> congelado.json: SHA-256 de los 15 archivos de pesos (3 modelos x 5 folds), de este script, datos.py,
            modelo.py, split_lesiones.csv y de los recortes de prueba; umbrales de 85 % de sensibilidad calculados en
            desarrollo (predicciones fuera de fold) y las reglas de evaluacion. Se niega a sobrescribirlo.
evaluar  -> comprueba que nada cambio desde congelar, predice la prueba con el PROMEDIO de los 5 modelos de fold de cada
            experimento, calcula metricas con IC por participante y comparaciones pareadas, escribe resultados/prueba_final/
            y crea PRUEBA_USADA.txt. Si ese archivo existe, se niega a evaluar otra vez.

Modelos declarados (no se elige entre ellos mirando la prueba):
  principal_escala_variable   = resultados/exp_base_repro        (recortes_380, ImageNet)
  escala_fija_imagenet        = resultados/exp_escala_fija       (recortes_fijo, ImageNet)
  escala_fija_preentrenado    = resultados/exp_preentrenado_fijo (recortes_fijo, preentrenado con CBIS-DDSM)
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

MODELOS = {
    'principal_escala_variable': {'exp': 'exp_base_repro', 'dir': 'data/recortes_380'},
    'escala_fija_imagenet': {'exp': 'exp_escala_fija', 'dir': 'data/recortes_fijo'},
    'escala_fija_preentrenado': {'exp': 'exp_preentrenado_fijo', 'dir': 'data/recortes_fijo'},
}
PARES = [('escala_fija_preentrenado', 'escala_fija_imagenet'),      # criterio preregistrado
         ('escala_fija_imagenet', 'principal_escala_variable'),
         ('escala_fija_preentrenado', 'principal_escala_variable')]
FOLDS = [0, 1, 2, 3, 4]
SPLIT, INVENTARIO = 'split_lesiones.csv', 'recortes_inventario.csv'
CODIGO = ['prueba_unica.py', 'datos.py', 'modelo.py', 'split_lesiones.csv']
CONGELADO, USADA, SALIDA = Path('congelado.json'), Path('PRUEBA_USADA.txt'), Path('resultados/prueba_final')
PREV = 0.02
REGLAS = {'prediccion': 'promedio de las probabilidades de los 5 modelos de fold', 'umbral': 'sensibilidad >= 85 % en desarrollo, '
          'predicciones fuera de fold del mismo experimento (se predice maligno si prob >= umbral)',
          'ic': 'bootstrap por participante, 10000 remuestras, semilla 42', 'prevalencia_ajuste': PREV,
          'modelo_prototipo': 'escala_fija_preentrenado (mayor AUC fuera de fold en desarrollo entre los de escala fija)'}


# ---------------------------------------------------------------- utilidades
def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def pesos(exp, k):
    return Path('resultados') / exp / f'pesos_fold{k}.weights.h5'


def auc(y, p):
    n1 = int(np.sum(y == 1))
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def umbral_85(y, p):
    """Mayor umbral con sensibilidad >= 85 %: el k-esimo puntaje positivo mas alto, k = ceil(0.85 * n_positivos)."""
    pos = np.sort(p[y == 1])[::-1]
    k = math.ceil(round(0.85 * len(pos), 9))
    return float(pos[k - 1])


def sens_esp(y, p, t):
    pred = p >= t
    return float((pred & (y == 1)).sum() / (y == 1).sum()), float((~pred & (y == 0)).sum() / (y == 0).sum())


def wilson(k, n, z=1.96):
    if n == 0:
        return float('nan'), float('nan')
    p, d = k / n, 1 + z * z / n
    c, r = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d


def ppv_ajustado(sens, esp, prev=PREV):
    return sens * prev / (sens * prev + (1 - esp) * (1 - prev))


def remuestras(part, n, rng):
    ups = pd.unique(part)
    filas = {u: np.where(part == u)[0] for u in ups}
    for _ in range(n):
        yield np.concatenate([filas[u] for u in rng.choice(ups, len(ups))])


def ic_percentil(x):
    x = np.array([v for v in x if not np.isnan(v)])
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (float('nan'), float('nan'))


def estado_actual():
    sp = pd.read_csv(SPLIT)
    prueba = sp[sp['conjunto'] == 'test']['lesion_id'].tolist()
    est = {'pesos': {}, 'codigo': {}}
    for spec in MODELOS.values():
        for k in FOLDS:
            r = pesos(spec['exp'], k)
            if not r.exists():
                sys.exit(f'Falta {r}. Entrena ese experimento con --guardar-modelos.')
            est['pesos'][str(r)] = sha256(r)
    for f in CODIGO:
        est['codigo'][f] = sha256(f) if Path(f).exists() else 'NO EXISTE'
    h = hashlib.sha256()
    for d in sorted({s['dir'] for s in MODELOS.values()}):
        for lid in sorted(prueba):
            h.update(f'{d}/{lid}:{sha256(Path(d) / (lid + ".png"))}\n'.encode())
    est['recortes_prueba'] = h.hexdigest()
    return est


def dev_oof(exp):
    o = pd.read_csv(Path('resultados') / exp / 'oof_predicciones.csv')
    return o['y'].values.astype(int), o['prob'].values


# ---------------------------------------------------------------- congelar
def congelar(args):
    if CONGELADO.exists():
        sys.exit(f'{CONGELADO} ya existe: el congelamiento no se repite. Si de verdad cambiaste algo, borra el archivo '
                 'a mano y deja constancia de por que.')
    est = estado_actual()
    dev, umbrales = {}, {}
    print(f'{"modelo":28s} {"AUC dev OOF":>12s} {"umbral":>8s} {"sens":>6s} {"esp":>6s}')
    for nombre, spec in MODELOS.items():
        y, p = dev_oof(spec['exp'])
        t = umbral_85(y, p)
        s, e = sens_esp(y, p, t)
        umbrales[nombre] = t
        dev[nombre] = {'auc_oof': auc(y, p), 'sens': s, 'esp': e, 'n': int(len(y))}
        print(f'{nombre:28s} {auc(y, p):12.3f} {t:8.3f} {s:6.3f} {e:6.3f}')
    CONGELADO.write_text(json.dumps({'fecha': datetime.datetime.now().isoformat(timespec='seconds'), 'reglas': REGLAS,
                                     'modelos': MODELOS, 'umbrales': umbrales, 'dev_oof': dev, 'estado': est},
                                    indent=2, ensure_ascii=False))
    print(f'\nCongelado en {CONGELADO}. Compara las columnas umbral/sens/esp con lo que imprimio evaluar_oof.py de cada '
          'experimento (deben coincidir). A partir de ahora no cambies pesos, recortes ni codigo.')


# ---------------------------------------------------------------- evaluar
def predecir_ensamble(nombre, spec):
    """Devuelve (tabla de prueba, matriz n x 5 de probabilidades de cada modelo de fold)."""
    import tensorflow as tf
    from datos import crear_test
    from modelo import construir_modelo
    ds, test = crear_test(confirmo_corte_80=True, dir_recortes=spec['dir'], batch=8)
    cols = []
    for k in FOLDS:
        tf.keras.backend.clear_session()
        modelo, _ = construir_modelo(pesos='imagenet')  # igual que en el entrenamiento; load_weights sobrescribe todos los pesos
        modelo.load_weights(pesos(spec['exp'], k))
        cols.append(modelo.predict(ds, verbose=0).ravel())
        print(f'  {nombre}: fold {k} listo', flush=True)
    return test.reset_index(drop=True), np.column_stack(cols)


def lineas_base():
    sp = pd.read_csv(SPLIT)
    sp['y'] = (sp['label'] == 'MALIGNO').astype(int)
    inv = pd.read_csv(INVENTARIO)[['lesion_id', 'bbox_alto', 'bbox_ancho']]
    sp = sp.merge(inv, on='lesion_id', how='left')
    sp['lado'] = sp[['bbox_alto', 'bbox_ancho']].max(axis=1)
    dev, te = sp[sp.conjunto == 'dev'], sp[sp.conjunto == 'test']
    tasa = dev.groupby('tipo_lesion')['y'].mean()
    signo = 1 if auc(dev['y'].values, dev['lado'].fillna(0).values) >= 0.5 else -1
    return {'regla_por_tipo': (te['lesion_id'].values, te['tipo_lesion'].map(tasa).values),
            'tamano_de_la_lesion': (te['lesion_id'].values, signo * te['lado'].fillna(0).values)}


def evaluar(args):
    if not args.confirmo_corte_80:
        sys.exit('La prueba esta reservada. Agrega --confirmo-corte-80 solo cuando los modelos esten congelados.')
    if USADA.exists():
        sys.exit(f'{USADA} existe: la prueba YA se uso. No se evalua otra vez.\n{USADA.read_text()}')
    if not CONGELADO.exists():
        sys.exit('Falta congelado.json. Corre primero: python3 prueba_unica.py congelar')
    c = json.loads(CONGELADO.read_text())
    est = estado_actual()
    cambios = [f'{k}' for sec in ('pesos', 'codigo') for k, v in est[sec].items() if v != c['estado'][sec].get(k)]
    if est['recortes_prueba'] != c['estado']['recortes_prueba']:
        cambios.append('recortes de prueba')
    if cambios:
        sys.exit('Algo cambio desde el congelamiento, no se evalua:\n  ' + '\n  '.join(cambios))

    SALIDA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    tablas, filas, resumen = {}, [], []
    for nombre, spec in MODELOS.items():
        test, P = predecir_ensamble(nombre, spec)
        y, p, tipo, part = test['y'].values.astype(int), P.mean(axis=1), test['tipo_lesion'].values, test['participante'].values
        t = c['umbrales'][nombre]
        s, e = sens_esp(y, p, t)
        npos, nneg = int((y == 1).sum()), int((y == 0).sum())
        boots = {'GLOBAL': [], **{str(x): [] for x in sorted(set(tipo))}}
        for idx in remuestras(part, 10000, rng):
            boots['GLOBAL'].append(auc(y[idx], p[idx]))
            for x in set(tipo):
                m = tipo[idx] == x
                boots[str(x)].append(auc(y[idx][m], p[idx][m]))
        for g, vals in boots.items():
            m = np.ones(len(y), bool) if g == 'GLOBAL' else tipo == g
            lo, hi = ic_percentil(vals)
            filas.append({'modelo': nombre, 'metrica': f'AUC {g}', 'valor': round(auc(y[m], p[m]), 3), 'ic95_bajo': round(lo, 3),
                          'ic95_alto': round(hi, 3), 'n': int(m.sum()), 'positivos': int((y[m] == 1).sum())})
        sl, sh = wilson(round(s * npos), npos)
        el, eh = wilson(round(e * nneg), nneg)
        for met, v, lo, hi in (('sensibilidad al umbral congelado', s, sl, sh), ('especificidad al umbral congelado', e, el, eh)):
            filas.append({'modelo': nombre, 'metrica': met, 'valor': round(v, 3), 'ic95_bajo': round(lo, 3), 'ic95_alto': round(hi, 3),
                          'n': len(y), 'positivos': npos})
        filas.append({'modelo': nombre, 'metrica': f'VPP ajustado a prevalencia {int(PREV * 100)} %', 'valor': round(ppv_ajustado(s, e), 3),
                      'ic95_bajo': np.nan, 'ic95_alto': np.nan, 'n': len(y), 'positivos': npos})
        aucs_fold = [auc(y, P[:, k]) for k in range(P.shape[1])]
        filas.append({'modelo': nombre, 'metrica': 'AUC de cada modelo de fold (min / max)', 'valor': round(float(np.nanmin(aucs_fold)), 3),
                      'ic95_bajo': round(float(np.nanmax(aucs_fold)), 3), 'ic95_alto': np.nan, 'n': len(y), 'positivos': npos})
        out = test[['lesion_id', 'participante', 'tipo_lesion', 'y']].copy()
        for k in range(P.shape[1]):
            out[f'prob_fold{k}'] = P[:, k]
        out['prob_promedio'] = p
        out.to_csv(SALIDA / f'predicciones_{nombre}.csv', index=False)
        tablas[nombre] = out
        resumen.append(f'{nombre}: AUC {auc(y, p):.3f} | umbral {t:.3f} -> sens {s:.3f} ({sl:.2f}-{sh:.2f}), esp {e:.3f} ({el:.2f}-{eh:.2f}), '
                       f'VPP a {int(PREV * 100)} % = {ppv_ajustado(s, e):.3f} | AUC por fold {min(aucs_fold):.3f}-{max(aucs_fold):.3f}')

    for nombre, (ids, score) in lineas_base().items():                   # lineas base en la MISMA prueba
        ref = tablas[next(iter(MODELOS))].set_index('lesion_id')
        y = ref.loc[ids, 'y'].values.astype(int)
        filas.append({'modelo': 'linea_base', 'metrica': f'AUC {nombre}', 'valor': round(auc(y, np.asarray(score, float)), 3),
                      'ic95_bajo': np.nan, 'ic95_alto': np.nan, 'n': len(y), 'positivos': int(y.sum())})
        resumen.append(f'linea base {nombre}: AUC {auc(y, np.asarray(score, float)):.3f}')

    comp = []
    for a, b in PARES:
        ta, tb = tablas[a].set_index('lesion_id'), tablas[b].set_index('lesion_id').loc[tablas[a]['lesion_id']]
        y, pa, pb, part = ta['y'].values.astype(int), ta['prob_promedio'].values, tb['prob_promedio'].values, ta['participante'].values
        d = [auc(y[i], pa[i]) - auc(y[i], pb[i]) for i in remuestras(part, 10000, rng)]
        lo, hi = ic_percentil(d)
        est_d = auc(y, pa) - auc(y, pb)
        comp.append({'A': a, 'B': b, 'diferencia_auc': round(est_d, 3), 'ic95_bajo': round(lo, 3), 'ic95_alto': round(hi, 3),
                     'excluye_0': bool(lo > 0 or hi < 0)})
        resumen.append(f'{a} - {b}: {est_d:+.3f} (IC {lo:.3f} a {hi:.3f}) {"DEMOSTRABLE" if (lo > 0 or hi < 0) else "no demostrable"}')

    pd.DataFrame(filas).to_csv(SALIDA / 'metricas_prueba.csv', index=False)
    pd.DataFrame(comp).to_csv(SALIDA / 'comparaciones_prueba.csv', index=False)
    (SALIDA / 'resumen_prueba.txt').write_text('\n'.join(resumen), encoding='utf-8')
    USADA.write_text(f'Prueba evaluada el {datetime.datetime.now().isoformat(timespec="seconds")}. Congelado el {c["fecha"]}.\n'
                     'No se vuelve a evaluar. Resultados en resultados/prueba_final/\n')
    print('\n' + '\n'.join(resumen))
    print(f'\nArchivos en {SALIDA}/ . {USADA} creado: la prueba no se puede usar otra vez.')


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('congelar')
    ev = sub.add_parser('evaluar')
    ev.add_argument('--confirmo-corte-80', action='store_true')
    a = ap.parse_args(argv)
    {'congelar': congelar, 'evaluar': evaluar}[a.cmd](a)


if __name__ == '__main__':
    main()
