"""
datos.py  --  Semana 9, martes 6 oct (cargador de datos con TensorFlow)

Lee los recortes de 380x380 (PNG de 16 bits), arma los conjuntos de entrenamiento y validacion de un fold
de la validacion cruzada, calcula pesos de clase y aplica aumentacion SOLO al entrenamiento.
El conjunto de prueba (test) esta protegido: no se puede crear sin confirmarlo explicitamente (corte 80 %).

Uso tipico:
    from datos import crear_fold
    train_ds, val_ds, pesos, train_df, val_df = crear_fold(fold=0)
    modelo.fit(train_ds, validation_data=val_ds, class_weight=pesos, epochs=...)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

SEMILLA = 42
TAM = 380
AUTOTUNE = tf.data.AUTOTUNE


def cargar_tabla(split='split_lesiones.csv', calidad='calidad_recortes.csv', solo_alta_confianza=False):
    """Tabla de lesiones con la clase (y=1 maligno). Opcional: solo las de alta confianza (analisis de sensibilidad)."""
    t = pd.read_csv(split)
    if solo_alta_confianza:
        c = pd.read_csv(calidad)[['lesion_id', 'confianza']]
        t = t.merge(c, on='lesion_id')
        t = t[t['confianza'] == 'alta_confianza']
    t = t.copy()
    t['y'] = (t['label'] == 'MALIGNO').astype(int)
    return t


def pesos_de_clase(y):
    """Pesos inversamente proporcionales a la frecuencia de cada clase (compensa el desbalance)."""
    y = np.asarray(y)
    n, n1 = len(y), int(y.sum())
    n0 = n - n1
    return {0: n / (2 * n0), 1: n / (2 * n1)}


def _leer(ruta, y, tam):
    img = tf.io.decode_png(tf.io.read_file(ruta), channels=1, dtype=tf.uint16)
    return tf.ensure_shape(img, [tam, tam, 1]), y


def _a_modelo(img, y):
    """uint16 (0-65535) -> float32 en 0-255 con 3 canales. EfficientNet de Keras espera 0-255 y normaliza por dentro."""
    x = tf.cast(img, tf.float32) * (255.0 / 65535.0)
    return tf.repeat(x, 3, axis=-1), y


def _aumentador():
    # Cambios geometricos y de contraste leves. No se usa desenfoque ni ruido: borrarian las calcificaciones.
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal_and_vertical', seed=SEMILLA),
        tf.keras.layers.RandomRotation(0.04, fill_mode='reflect', seed=SEMILLA),      # aprox. +-14 grados
        tf.keras.layers.RandomZoom(0.1, fill_mode='reflect', seed=SEMILLA),
        tf.keras.layers.RandomContrast(0.1, seed=SEMILLA),
    ])


def hacer_ds(df, dir_recortes, batch, entrenar, tam=TAM, aumentar=True):
    rutas = [str(Path(dir_recortes) / f'{i}.png') for i in df['lesion_id']]
    faltan = [r for r in rutas if not os.path.exists(r)]
    if faltan:
        raise FileNotFoundError(f'Faltan {len(faltan)} recortes en {dir_recortes}, p. ej. {faltan[0]}')
    ds = tf.data.Dataset.from_tensor_slices((rutas, df['y'].values.astype('float32')))
    ds = ds.map(lambda r, y: _leer(r, y, tam), num_parallel_calls=AUTOTUNE).cache()   # cache en uint16: ligero
    if entrenar:
        ds = ds.shuffle(len(df), seed=SEMILLA, reshuffle_each_iteration=True)
    ds = ds.map(_a_modelo, num_parallel_calls=AUTOTUNE)
    if entrenar and aumentar:
        aug = _aumentador()
        ds = ds.map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0.0, 255.0), y), num_parallel_calls=AUTOTUNE)
    return ds.batch(batch).prefetch(AUTOTUNE)


def crear_fold(fold, dir_recortes='data/recortes_380', batch=16, aumentar=True, solo_alta_confianza=False,
               tam=TAM, split='split_lesiones.csv', calidad='calidad_recortes.csv', verbose=True):
    """Entrenamiento = dev sin el fold; validacion = el fold. Verifica que no haya participantes compartidos."""
    t = cargar_tabla(split, calidad, solo_alta_confianza)
    dev = t[t['conjunto'] == 'dev']
    train, val = dev[dev['fold'] != fold], dev[dev['fold'] == fold]
    if len(val) == 0:
        raise ValueError(f'El fold {fold} no existe o esta vacio')
    compartidos = set(train['participante']) & set(val['participante'])
    if compartidos:
        raise RuntimeError(f'FUGA: {len(compartidos)} participantes estan en entrenamiento y validacion')
    if verbose:
        print(f'Fold {fold}: entrenamiento {len(train)} lesiones ({int(train.y.sum())} malignas) | '
              f'validacion {len(val)} ({int(val.y.sum())} malignas) | sin participantes compartidos')
    return (hacer_ds(train, dir_recortes, batch, True, tam, aumentar),
            hacer_ds(val, dir_recortes, batch, False, tam),
            pesos_de_clase(train['y']), train, val)


def crear_test(confirmo_corte_80=False, dir_recortes='data/recortes_380', batch=16, tam=TAM,
               split='split_lesiones.csv', calidad='calidad_recortes.csv', solo_alta_confianza=False):
    """Conjunto de prueba. RESERVADO: solo se usa una vez, para el corte del 80 %."""
    if not confirmo_corte_80:
        raise PermissionError('El conjunto de prueba esta reservado hasta el corte del 80 %. '
                              'Usa confirmo_corte_80=True solo cuando el modelo ya este congelado.')
    t = cargar_tabla(split, calidad, solo_alta_confianza)
    test = t[t['conjunto'] == 'test']
    return hacer_ds(test, dir_recortes, batch, False, tam), test