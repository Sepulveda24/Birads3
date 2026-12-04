"""
entrenar_cv.py  --  Semana 9, viernes 9 oct (protocolo de experimentos: validacion cruzada por paciente)

Para cada fold de dev:  etapa 1 (cabeza, base congelada, lr1)  ->  etapa 2 (ultimas N capas, lr2).
Numero de epocas FIJO de antemano (no se elige la "mejor epoca" mirando el fold que luego se reporta: eso
inflaria el resultado). Se guardan, para cada experimento, en resultados/<nombre>/:
  config.json              parametros y versiones (reproducibilidad)
  log_entrenamiento.csv    perdida, AUC, sensibilidad... por epoca, de entrenamiento y validacion
  oof_predicciones.csv     prediccion de cada lesion cuando estuvo en validacion (fuera de fold)
  pesos_fold<k>.weights.h5 (opcional, --guardar-modelos)
El conjunto de prueba NO se usa.

Uso en Colab (GPU), desde la carpeta con datos.py, modelo.py y los datos:
  !python3 entrenar_cv.py --nombre exp_base
  !python3 entrenar_cv.py --nombre exp_sin_ajuste_fino --etapa2 0
  !python3 entrenar_cv.py --nombre exp_sin_imagenet --pesos none
  !python3 entrenar_cv.py --nombre exp_alta_confianza --solo-alta-confianza
  !python3 entrenar_cv.py --nombre prueba --folds 0 --etapa1 1 --etapa2 1      # prueba rapida
"""
import argparse
import datetime
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score

from datos import crear_fold
from modelo import semillas, construir_modelo, compilar, descongelar

SEMILLA = 42


def registrar(historial, fold, etapa, offset):
    h = pd.DataFrame(historial.history)
    h.insert(0, 'epoca', np.arange(1, len(h) + 1) + offset)
    h.insert(0, 'etapa', etapa)
    h.insert(0, 'fold', fold)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nombre', default='exp_base')
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--etapa1', type=int, default=8, help='epocas con la base congelada')
    ap.add_argument('--etapa2', type=int, default=15, help='epocas con las ultimas N capas descongeladas (0 = omitir)')
    ap.add_argument('--lr1', type=float, default=1e-3)
    ap.add_argument('--lr2', type=float, default=1e-5)
    ap.add_argument('--ultimas', type=int, default=40)
    ap.add_argument('--pesos', default='imagenet', choices=['imagenet', 'none'])
    ap.add_argument('--sin-aumentacion', action='store_true')
    ap.add_argument('--solo-alta-confianza', action='store_true')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--tam', type=int, default=380)
    ap.add_argument('--dir', default='data/recortes_380')
    ap.add_argument('--salida', default='resultados')
    ap.add_argument('--guardar-modelos', action='store_true')
    ap.add_argument('--semilla', type=int, default=42, help='semilla de la corrida')
    ap.add_argument('--pesos-iniciales', default=None, help='.weights.h5 de un preentrenamiento')
    a, extra = ap.parse_known_args()
    extra = [x for x in extra if x != '-f' and not x.endswith('.json')]
    if extra:
        print(f'AVISO: argumentos NO reconocidos (se ignoran): {extra}', flush=True)

    out = Path(a.salida) / a.nombre
    out.mkdir(parents=True, exist_ok=True)
    config = vars(a) | {'fecha': datetime.datetime.now().isoformat(timespec='seconds'),
                        'tensorflow': tf.__version__, 'keras': tf.keras.__version__, 'semilla': a.semilla,
                        'gpus': [d.name for d in tf.config.list_physical_devices('GPU')]}
    (out / 'config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False))
    if not config['gpus']:
        print('AVISO: no hay GPU. Esto sera muy lento. Activa la T4 en Colab.', flush=True)
    print(f'Experimento "{a.nombre}" -> {out}\n', flush=True)

    logs, oof = [], []
    t_total = time.time()
    for f in a.folds:
        t0 = time.time()
        tf.keras.backend.clear_session()
        gc.collect()
        semillas(a.semilla)
        tr, va, pesos_clase, tdf, vdf = crear_fold(f, dir_recortes=a.dir, batch=a.batch, tam=a.tam,
                                                   aumentar=not a.sin_aumentacion,
                                                   solo_alta_confianza=a.solo_alta_confianza)
        modelo, base = construir_modelo(tam=a.tam, pesos=None if a.pesos == 'none' else 'imagenet')
        if a.pesos_iniciales:
            modelo.load_weights(a.pesos_iniciales)
        compilar(modelo, a.lr1)
        h1 = modelo.fit(tr, validation_data=va, epochs=a.etapa1, class_weight=pesos_clase, verbose=0)
        logs.append(registrar(h1, f, 'etapa1_cabeza', 0))
        if a.etapa2 > 0:
            descongelar(modelo, base, a.ultimas)
            compilar(modelo, a.lr2)
            h2 = modelo.fit(tr, validation_data=va, epochs=a.etapa2, class_weight=pesos_clase, verbose=0)
            logs.append(registrar(h2, f, 'etapa2_ajuste_fino', a.etapa1))
        prob = modelo.predict(va, verbose=0).ravel()
        oof.append(pd.DataFrame({'lesion_id': vdf['lesion_id'].values, 'fold': f,
                                 'y': vdf['y'].values, 'prob': prob}))
        auc = roc_auc_score(vdf['y'], prob) if vdf['y'].nunique() == 2 else float('nan')
        print(f'Fold {f}: AUC en validacion {auc:.3f} | {time.time() - t0:.0f} s', flush=True)
        if a.guardar_modelos:
            modelo.save_weights(out / f'pesos_fold{f}.weights.h5')
        # se escribe despues de cada fold. Si el experimento ya tenia resultados de OTROS folds (corridas
        # anteriores con --folds distintos), se conservan; los de los folds que se corren ahora se reemplazan.
        for nombre, nuevos in (('log_entrenamiento.csv', pd.concat(logs)), ('oof_predicciones.csv', pd.concat(oof))):
            previo = out / nombre
            if previo.exists():
                viejo = pd.read_csv(previo)
                viejo = viejo[~viejo['fold'].isin(nuevos['fold'].unique())]
                nuevos = pd.concat([viejo, nuevos]).sort_values('fold', kind='stable')
            nuevos.to_csv(previo, index=False)

    o = pd.read_csv(out / 'oof_predicciones.csv')
    print(f'\nAUC global fuera de fold ({len(o)} lesiones, folds {sorted(o.fold.unique())}): {roc_auc_score(o.y, o.prob):.3f} | '
          f'tiempo total {(time.time() - t_total) / 60:.1f} min')
    print(f'Archivos en {out}/ . Siguiente: python3 evaluar_oof.py --nombre {a.nombre}')


if __name__ == '__main__':
    sys.exit(main())