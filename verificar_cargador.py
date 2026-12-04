"""
verificar_cargador.py  --  comprueba que RECARGAR los pesos guardados reproduce las predicciones fuera de fold (NO toca la prueba)

Replica el patron de prueba_unica.py / inferencia_sin_roi.py / gradcam.py: por cada fold se limpia la sesion, se construye el modelo, se cargan
los pesos de ese fold y se puntuan lesiones de DESARROLLO que ese fold dejo fuera; luego se compara con la probabilidad que quedo en
oof_predicciones.csv durante el entrenamiento. Si no coinciden, NO se debe correr la prueba.

  python3 verificar_cargador.py            # 20 lesiones por fold (3 modelos x 5 folds)
  python3 verificar_cargador.py 8          # solo 8 por fold (mas rapido)
  python3 verificar_cargador.py --sin-xla  # sin compilacion XLA (el entrenamiento predecia sin XLA): aisla el ruido numerico
Criterio: diferencia maxima < 0.01 (la diferencia con XLA/orden de operaciones es de milesimas).
"""
import sys

import cv2
import numpy as np
import pandas as pd

EXPS = {'exp_base_repro': 'data/recortes_380', 'exp_escala_fija': 'data/recortes_fijo', 'exp_preentrenado_fijo': 'data/recortes_fijo'}
TOLERANCIA = 0.01


def main():
    import tensorflow as tf
    sys.path.insert(0, '.')
    from modelo import construir_modelo
    pos = [x for x in sys.argv[1:] if not x.startswith('--')]
    n = int(pos[0]) if pos else 20
    sin_xla = '--sin-xla' in sys.argv
    peor_global, filas = 0.0, []
    for exp, carpeta in EXPS.items():
        o = pd.read_csv(f'resultados/{exp}/oof_predicciones.csv')
        for k in range(5):
            sub = o[o.fold == k].head(n)
            tf.keras.backend.clear_session()
            m, _ = construir_modelo(pesos='imagenet')
            m.load_weights(f'resultados/{exp}/pesos_fold{k}.weights.h5')
            if sin_xla:
                m.jit_compile = False
            X = np.stack([cv2.imread(f'{carpeta}/{i}.png', cv2.IMREAD_UNCHANGED) for i in sub.lesion_id]).astype(np.float32) * (255.0 / 65535.0)
            p = m.predict(np.repeat(X[..., None], 3, axis=-1), batch_size=16, verbose=0).ravel()
            d = np.abs(p - sub.prob.values)
            peor_global = max(peor_global, float(d.max()))
            filas.append((exp, k, len(sub), float(d.mean()), float(d.max())))
            print(f'{exp:24s} fold {k}: {len(sub)} lesiones | diferencia media {d.mean():.4f}, maxima {d.max():.4f}', flush=True)
    print('\nRESULTADO:', 'OK, recargar los pesos reproduce las predicciones (maxima {:.4f}).'.format(peor_global) if peor_global < TOLERANCIA
          else f'FALLA: diferencia maxima {peor_global:.4f} >= {TOLERANCIA}. No corras la prueba; pega esta salida.')


if __name__ == '__main__':
    main()
