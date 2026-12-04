"""
extraer_caracteristicas.py  --  Plan B sin GPU (Transfer Learning por extraccion de caracteristicas)

Pasa cada recorte UNA sola vez por EfficientNet-B4 (pesos de ImageNet, congelada) y guarda el vector de
1792 numeros que resume la imagen. Despues, clasificar_caracteristicas.py entrena un clasificador sencillo
sobre esos vectores (en segundos, en cualquier computadora). Equivale a la ETAPA 1 del plan (base
congelada), sin aumentacion y sin ajuste fino. Solo usa 'dev': el test no se extrae.

Corre en CPU (Colab con entorno de ejecucion "CPU", o un Mac con TensorFlow). Con GPU es mucho mas rapido.
Uso:  python3 extraer_caracteristicas.py                       # lo ya hecho: capa final, promedio global (1792)
      python3 extraer_caracteristicas.py --capas block5f_add block6h_add top_activation --pool avgmax \
                                         --flip --salida caracteristicas_multi.npz
Capas utiles de EfficientNet-B4 (final de cada etapa): block3d_add, block4f_add, block5f_add, block6h_add,
block7b_add, top_activation. Las capas intermedias conservan mas textura y detalle fino que la final.
--pool avg = promedio global; max = maximo global (util para puntos brillantes, como calcificaciones);
avgmax = ambos. --flip promedia las caracteristicas de la imagen y de su version volteada.
Salida: caracteristicas_dev.npz  (lesion_id, X, y)
"""
import argparse
import sys
import time

import numpy as np
import tensorflow as tf

from datos import cargar_tabla, hacer_ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='data/recortes_380')
    ap.add_argument('--tam', type=int, default=380)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--pesos', default='imagenet', choices=['imagenet', 'none'])
    ap.add_argument('--split', default='split_lesiones.csv')
    ap.add_argument('--salida', default='caracteristicas_dev.npz')
    ap.add_argument('--capas', nargs='+', default=['top_activation'])
    ap.add_argument('--pool', default='avg', choices=['avg', 'max', 'avgmax'])
    ap.add_argument('--flip', action='store_true', help='promediar con la imagen volteada (TTA)')
    ap.add_argument('--limite', type=int, default=None, help='solo las primeras N lesiones (prueba rapida)')
    a, _ = ap.parse_known_args()

    t = cargar_tabla(split=a.split)
    dev = t[t['conjunto'] == 'dev'].reset_index(drop=True)
    if a.limite:
        dev = dev.iloc[:a.limite]
    print(f'Capas: {a.capas} | pool: {a.pool} | flip: {a.flip}', flush=True)
    print(f'Lesiones de dev a procesar: {len(dev)} | GPU: {bool(tf.config.list_physical_devices("GPU"))}', flush=True)

    base = tf.keras.applications.EfficientNetB4(include_top=False, weights=None if a.pesos == 'none' else 'imagenet',
                                                input_shape=(a.tam, a.tam, 3))
    salidas = [base.get_layer(n).output for n in a.capas]
    extractor = tf.keras.Model(base.input, salidas)

    def vector(x):
        mapas = extractor(x, training=False)
        mapas = mapas if isinstance(mapas, (list, tuple)) else [mapas]
        partes = []
        for m in mapas:
            if a.pool in ('avg', 'avgmax'):
                partes.append(tf.reduce_mean(m, axis=[1, 2]))
            if a.pool in ('max', 'avgmax'):
                partes.append(tf.reduce_max(m, axis=[1, 2]))
        return tf.concat(partes, axis=-1)
    ds = hacer_ds(dev, a.dir, a.batch, entrenar=False, tam=a.tam)       # sin barajar: mismo orden que 'dev'
    feats, t0 = [], time.time()
    for i, (x, _) in enumerate(ds, 1):
        v = vector(x)
        if a.flip:
            v = (v + vector(tf.reverse(x, axis=[2]))) / 2.0
        feats.append(v.numpy())
        hecho = min(i * a.batch, len(dev))
        if i == 1 or hecho % 40 < a.batch or hecho == len(dev):
            seg = time.time() - t0
            print(f'  {hecho}/{len(dev)} | {seg:.0f} s | faltan ~{seg / hecho * (len(dev) - hecho) / 60:.1f} min', flush=True)
    X = np.concatenate(feats)
    np.savez(a.salida, lesion_id=dev['lesion_id'].values, X=X, y=dev['y'].values)
    print(f'Guardado: {a.salida} | forma {X.shape} | {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    sys.exit(main())