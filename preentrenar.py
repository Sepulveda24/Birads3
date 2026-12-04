"""
preentrenar.py  --  Semana 11 (preentrenamiento benigno/maligno con lesiones de CBIS-DDSM que NO son BI-RADS 3)

Misma receta que tu experimento principal (modelo.py: EfficientNet-B4, etapa 1 con la base congelada y etapa 2 con las
ultimas 40 capas, mismas tasas, 8 + 15 epocas FIJAS declaradas antes de entrenar). Usa tu datos.hacer_ds para leer los
recortes y aplicar la misma aumentacion. La validacion interna (10 % de participantes) SOLO informa: no elige epoca.

Antes de entrenar verifica que ninguna participante del preentrenamiento este en split_lesiones.csv (dev o test).
Salida en resultados/<nombre>/: pesos_preentrenado.weights.h5, log_entrenamiento.csv, config.json

Uso (desde ~/birads3_project):
  python3 preentrenar.py --limite 64 --etapa1 1 --etapa2 1 --nombre prueba_pre    # prueba rapida
  python3 preentrenar.py                                                         # corrida completa
Despues:  python3 entrenar_cv.py --nombre exp_preentrenado_fijo --dir data/recortes_fijo \
              --pesos-iniciales resultados/preentrenado/pesos_preentrenado.weights.h5 --guardar-modelos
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

from datos import hacer_ds, pesos_de_clase
from modelo import semillas, construir_modelo, compilar, descongelar

SEMILLA = 42


def cinco_digitos(serie):
    return set(serie.astype(str).str.extract(r'(\d{5})')[0].dropna())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nombre', default='preentrenado')
    ap.add_argument('--split', default='preentrenamiento_split.csv')
    ap.add_argument('--dir', default='data/recortes_pre')
    ap.add_argument('--bi-rads3', default='split_lesiones.csv', help='tabla del trabajo principal, para verificar que no haya fuga')
    ap.add_argument('--etapa1', type=int, default=8)
    ap.add_argument('--etapa2', type=int, default=15)
    ap.add_argument('--lr1', type=float, default=1e-3)
    ap.add_argument('--lr2', type=float, default=1e-5)
    ap.add_argument('--ultimas', type=int, default=40)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--tam', type=int, default=380)
    ap.add_argument('--salida', default='resultados')
    ap.add_argument('--limite', type=int, default=None, help='usar solo N lesiones (prueba rapida)')
    a = ap.parse_args()

    t = pd.read_csv(a.split)
    if a.limite:                                   # prueba rapida: ~N/4 lesiones por (validacion, clase)
        t = t.groupby(['val', 'y']).head(max(a.limite // 4, 2))
    # ---- anti-fuga: ninguna participante con lesion BI-RADS 3 puede estar en el preentrenamiento
    comun = cinco_digitos(t['participante']) & cinco_digitos(pd.read_csv(a.bi_rads3)['participante'])
    if comun:
        sys.exit(f'FUGA: {len(comun)} participantes del preentrenamiento estan en {a.bi_rads3}, p. ej. {sorted(comun)[:3]}')
    tr, va = t[t.val == 0].copy(), t[t.val == 1].copy()
    if va.y.nunique() < 2:
        print('AVISO: la validacion interna tiene una sola clase; el AUC no se puede calcular (normal en la prueba rapida).')
    print(f'Preentrenamiento: {len(tr)} lesiones de entrenamiento ({int(tr.y.sum())} malignas) | '
          f'validacion interna {len(va)} ({int(va.y.sum())} malignas) | sin participantes de BI-RADS 3', flush=True)

    out = Path(a.salida) / a.nombre
    out.mkdir(parents=True, exist_ok=True)
    config = vars(a) | {'fecha': datetime.datetime.now().isoformat(timespec='seconds'), 'tensorflow': tf.__version__,
                        'keras': tf.keras.__version__, 'semilla': SEMILLA, 'n_entrenamiento': len(tr), 'n_validacion': len(va),
                        'gpus': [d.name for d in tf.config.list_physical_devices('GPU')]}
    (out / 'config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False))

    tf.keras.backend.clear_session()
    gc.collect()
    semillas(SEMILLA)
    ds_tr = hacer_ds(tr, a.dir, a.batch, True, a.tam, True)
    ds_va = hacer_ds(va, a.dir, a.batch, False, a.tam)
    modelo, base = construir_modelo(tam=a.tam, pesos='imagenet')
    pesos = pesos_de_clase(tr['y'])
    t0, logs = time.time(), []

    def registrar(h, etapa, offset):
        d = pd.DataFrame(h.history)
        d.insert(0, 'epoca', np.arange(1, len(d) + 1) + offset)
        d.insert(0, 'etapa', etapa)
        return d

    compilar(modelo, a.lr1)
    logs.append(registrar(modelo.fit(ds_tr, validation_data=ds_va, epochs=a.etapa1, class_weight=pesos, verbose=2),
                          'etapa1_cabeza', 0))
    if a.etapa2 > 0:
        descongelar(modelo, base, a.ultimas)
        compilar(modelo, a.lr2)
        logs.append(registrar(modelo.fit(ds_tr, validation_data=ds_va, epochs=a.etapa2,
                                         class_weight=pesos, verbose=2), 'etapa2_ajuste_fino', a.etapa1))
    pd.concat(logs).to_csv(out / 'log_entrenamiento.csv', index=False)
    modelo.save_weights(out / 'pesos_preentrenado.weights.h5')
    prob = modelo.predict(ds_va, verbose=0).ravel()
    auc = roc_auc_score(va['y'], prob) if va['y'].nunique() == 2 else float('nan')
    print(f'\nAUC en la validacion interna del preentrenamiento (solo informativo): {auc:.3f} | '
          f'tiempo {(time.time() - t0) / 60:.1f} min')
    print(f'Pesos guardados en {out}/pesos_preentrenado.weights.h5')


if __name__ == '__main__':
    sys.exit(main())
