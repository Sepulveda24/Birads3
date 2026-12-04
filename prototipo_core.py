"""
prototipo_core.py  --  logica del prototipo (MVP): cargar mastografia, preprocesar, recortar la ventana fija y estimar el puntaje
Reusa TU pipeline (scripts/preprocesamiento_v2.py), TU recorte (generar_recortes.py) y TUS pesos por fold.

Prueba SIN interfaz (valida la carga de pesos con TensorFlow; compara con las predicciones fuera de fold que ya tienes):
  python3 prototipo_core.py --autoverificar
"""
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pydicom

sys.path.insert(0, 'scripts')
sys.path.insert(0, '.')
from preprocesamiento_v2 import preprocesar                                   # noqa: E402,F401
from generar_recortes import extraer_cuadrado, reescalar                      # noqa: E402
from inferencia_sin_roi import filtrar_tejido, lote_ventanas, posiciones      # noqa: E402

TAM, FOLDS = 380, [0, 1, 2, 3, 4]
MM_VENTANA = 760 * 0.0435            # la ventana fija de CBIS-DDSM (760 px a 43.5 um) en milimetros: ~33 mm
EXP_DEFECTO = 'exp_preentrenado_fijo'


def leer_imagen(datos, nombre):
    """bytes del archivo -> (imagen uint16 en grises, mm por pixel o None)."""
    if nombre.lower().endswith(('.dcm', '.dicom')) or datos[128:132] == b'DICM':
        ds = pydicom.dcmread(io.BytesIO(datos))
        img = ds.pixel_array.astype(np.float64)
        if str(getattr(ds, 'PhotometricInterpretation', '')) == 'MONOCHROME1':
            img = img.max() - img
        ps = getattr(ds, 'ImagerPixelSpacing', None) or getattr(ds, 'PixelSpacing', None)
        return np.clip(img, 0, 65535).astype(np.uint16), (float(ps[0]) if ps else None)
    arr = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError('No se pudo leer el archivo como imagen.')
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2GRAY)
    return (arr.astype(np.uint16) * (257 if arr.dtype == np.uint8 else 1)), None


def ventana_px(mm, alto, ancho):
    w = int(round(MM_VENTANA / mm)) if mm else 760
    return int(max(min(w, alto, ancho), 64))


def centro_valido(alto, ancho, cy, cx, w):
    if w <= alto:
        cy = min(max(cy, w / 2), alto - w / 2)
    if w <= ancho:
        cx = min(max(cx, w / 2), ancho - w / 2)
    return cy, cx


def recorte(img, cy, cx, w):
    """Ventana fija de w px centrada en la lesion (desplazada si se sale de la imagen), reducida a 380x380."""
    cy, cx = centro_valido(*img.shape, cy, cx, w)
    cuad, _ = extraer_cuadrado(img, cy, cx, w)
    return reescalar(cuad, TAM), (cy, cx)


def a_modelo(rec):
    return np.repeat(rec.astype(np.float32)[..., None] * (255.0 / 65535.0), 3, axis=-1)[None]


def buscar(est, img, w, paso=0.5, min_tejido=0.2):
    """Sin ubicacion: desliza la ventana por el tejido y puntua cada posicion. Devuelve (posiciones, puntajes, puntajes por fold)."""
    pos = filtrar_tejido(img, posiciones(*img.shape, w, max(int(w * paso), 1)), w, min_tejido)
    p, pf = est.predecir(lote_ventanas(img, pos, w))
    return pos, p, pf


def referencias(clave='escala_fija_preentrenado'):
    """Umbral y desempeno en DESARROLLO tomados de congelado.json (None si todavia no se congelo)."""
    try:
        c = json.loads(Path('congelado.json').read_text())
        u, d = c['umbrales'][clave], c['dev_oof'][clave]
    except Exception:
        return None
    s, e = d['sens'], d['esp']
    return {'umbral': u, 'sens': s, 'esp': e, 'auc': d['auc_oof'], 'vpp2': s * 0.02 / (s * 0.02 + (1 - e) * 0.98)}


class Estimador:
    """Un solo modelo en memoria; cambia los pesos de cada fold para promediar los 5 (evita problemas de nombres de capas)."""

    def __init__(self, exp=EXP_DEFECTO):
        import tensorflow as tf
        from modelo import construir_modelo
        self.exp, self.actual = exp, None
        tf.keras.backend.clear_session()
        self.m, _ = construir_modelo(pesos='imagenet')  # igual que en el entrenamiento; load_weights sobrescribe todos los pesos

    def _usar(self, k):
        if self.actual != k:
            ruta = Path('resultados') / self.exp / f'pesos_fold{k}.weights.h5'
            if not ruta.exists():
                raise FileNotFoundError(f'Falta {ruta}')
            self.m.load_weights(ruta)
            self.actual = k

    def predecir_fold(self, x, k):
        self._usar(k)
        return self.m.predict(x, batch_size=16, verbose=0).ravel()

    def predecir(self, x):
        """x: (n, 380, 380, 3) -> (promedio de los 5 modelos, matriz 5 x n)."""
        por_fold = np.array([self.predecir_fold(x, k) for k in FOLDS])
        return por_fold.mean(axis=0), por_fold

    def cam(self, x):
        from gradcam import calcular_cam
        self._usar(0)
        return calcular_cam(self.m, x)


def autoverificar(exp=EXP_DEFECTO):
    import pandas as pd
    o = pd.read_csv(Path('resultados') / exp / 'oof_predicciones.csv').head(3)
    est = Estimador(exp)
    for r in o.itertuples():
        rec = cv2.imread(f'data/recortes_fijo/{r.lesion_id}.png', cv2.IMREAD_UNCHANGED)
        p = float(est.predecir_fold(a_modelo(rec), int(r.fold))[0])
        print(f'{r.lesion_id}: prototipo {p:.4f} | archivo fuera de fold {r.prob:.4f} | diferencia {abs(p - r.prob):.4f}')
    print('Las diferencias deben ser ~0 (milesimas). Si no, no uses el prototipo.')


if __name__ == '__main__':
    if '--autoverificar' in sys.argv:
        autoverificar()
    else:
        print(__doc__)
