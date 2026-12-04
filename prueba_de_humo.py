"""
prueba_de_humo.py  --  Semana 9, jueves 8 oct (¿puede el pipeline completo APRENDER?)

Se entrena el modelo con muy pocas imagenes reales (por defecto 32: 16 malignas + 16 benignas) SIN
aumentacion, y se comprueba que se puede "memorizar" ese lote: la perdida debe bajar con claridad y el AUC
en esas mismas imagenes debe acercarse a 1.0. Si no baja, hay un error en los datos, las etiquetas o el
modelo, y no tiene sentido entrenar en serio. Esto NO mide desempeno: solo que el codigo funciona.
Usa solo 'dev' (el conjunto de prueba no se toca).

Uso en Colab (con GPU), desde la carpeta que contiene datos.py, modelo.py y los datos:
  !python3 prueba_de_humo.py
Opciones:  --n 32  --epocas 25  --pesos imagenet|none  --tam 380  --dir data/recortes_380
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score

from datos import cargar_tabla, hacer_ds
from modelo import semillas, construir_modelo, compilar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=32)
    ap.add_argument('--epocas', type=int, default=40)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--pesos', default='imagenet', choices=['imagenet', 'none'])
    ap.add_argument('--tam', type=int, default=380)
    ap.add_argument('--dir', default='data/recortes_380')
    ap.add_argument('--split', default='split_lesiones.csv')
    a, _ = ap.parse_known_args()                      # tolera los argumentos de Jupyter/Colab

    semillas(42)
    t = cargar_tabla(split=a.split)
    dev = t[t['conjunto'] == 'dev']
    mitad = a.n // 2
    sub = pd.concat([dev[dev.y == 1].sample(mitad, random_state=42),
                     dev[dev.y == 0].sample(mitad, random_state=42)]).sample(frac=1, random_state=42)
    print(f'Muestra: {len(sub)} lesiones de dev ({int(sub.y.sum())} malignas, {int((1 - sub.y).sum())} benignas); '
          f'tipos: {sub.tipo_lesion.value_counts().to_dict()}', flush=True)

    ds = hacer_ds(sub, a.dir, batch=8, entrenar=True, tam=a.tam, aumentar=False)
    x, y = next(iter(ds))
    print(f'Primer lote: forma {tuple(x.shape)}, rango {float(tf.reduce_min(x)):.0f}-{float(tf.reduce_max(x)):.0f}, '
          f'etiquetas {y.numpy().astype(int).tolist()}', flush=True)

    pesos = None if a.pesos == 'none' else 'imagenet'
    print(f'Construyendo EfficientNet-B4 (pesos: {a.pesos})...', flush=True)
    modelo, _ = construir_modelo(tam=a.tam, pesos=pesos)
    compilar(modelo, lr=a.lr)

    t0 = time.time()
    log = []

    def al_final_de_epoca(e, logs):
        log.append(logs)
        if e == 0 or (e + 1) % 5 == 0:
            print(f'  epoca {e + 1:>3}: perdida {logs["loss"]:.3f} | AUC {logs["auc"]:.3f} | '
                  f'sensibilidad {logs["sensibilidad"]:.2f} | {time.time() - t0:.0f} s', flush=True)

    modelo.fit(ds, epochs=a.epocas, verbose=0,
               callbacks=[tf.keras.callbacks.LambdaCallback(on_epoch_end=al_final_de_epoca)])

    # Evaluacion sobre las MISMAS imagenes (sin barajar)
    ds_eval = hacer_ds(sub, a.dir, batch=8, entrenar=False, tam=a.tam)
    prob = modelo.predict(ds_eval, verbose=0).ravel()
    y_real = sub.y.values
    auc = roc_auc_score(y_real, prob)
    print(f'\nProbabilidad media predicha: malignas {prob[y_real == 1].mean():.2f} | benignas {prob[y_real == 0].mean():.2f}')
    print(f'AUC final sobre estas {len(sub)} imagenes: {auc:.3f}')
    p0, p1 = log[0]['loss'], log[-1]['loss']
    ok = (p1 < 0.5 * p0) and auc >= 0.95
    print(f'Perdida: {p0:.3f} -> {p1:.3f}')
    print('RESULTADO:', 'OK, el pipeline puede aprender (criterio de trabajo: perdida a menos de la mitad y AUC >= 0.95)'
          if ok else 'NO CONCLUYENTE: prueba con mas epocas (--epocas 80) o --lr 3e-3; si la perdida no baja, revisa datos/etiquetas.\n'
                     '(Con --pesos none la base es aleatoria y congelada: es normal que casi no aprenda.)')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())