"""
preprocesamiento_v2.py  --  Semana 8, lunes 28 sep
Pipeline de preprocesamiento segun SRS (CU-02, pasos 3 a 6):
  3. DICOM -> matriz de 16 bits (pydicom)
  4. Normalizacion por percentil 1-99
  5. CLAHE (tileGridSize 8x8, clipLimit 2.0)
  6. Filtro Gaussiano (kernel 5x5, sigma 1.0)
(El paso 7, segmentacion y recorte de la ROI, se agrega el miercoles.)

Uso desde la carpeta del proyecto (birads3_project):
  python3 scripts/preprocesamiento_v2.py --limite 5     # prueba rapida con 5 imagenes
  python3 scripts/preprocesamiento_v2.py                # las 438 series de birads3_casos_v2.csv

Salida: data/procesadas_v2/<serie_uid>.png (16 bits) y procesamiento_log.csv
No toca data/procesadas (las imagenes de la semana 5).
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom


@dataclass(frozen=True)
class Parametros:
    percentil_bajo: float = 1.0
    percentil_alto: float = 99.0
    clahe_clip: float = 2.0
    clahe_tile: tuple = (8, 8)
    gauss_kernel: tuple = (5, 5)
    gauss_sigma: float = 1.0


def leer_dicom(ruta):
    """Lee un DICOM y devuelve la imagen como uint16 (fondo oscuro, tejido claro)."""
    ds = pydicom.dcmread(ruta)
    img = ds.pixel_array.astype(np.float64)
    if str(getattr(ds, 'PhotometricInterpretation', '')) == 'MONOCHROME1':
        img = img.max() - img          # MONOCHROME1 viene invertido
    return np.clip(img, 0, 65535).astype(np.uint16)


def normalizar_percentiles(img, p=Parametros()):
    """Recorta en los percentiles 1 y 99 y reescala a 0..65535."""
    lo, hi = np.percentile(img, (p.percentil_bajo, p.percentil_alto))
    if hi <= lo:                       # imagen constante: evita dividir entre cero
        return np.zeros_like(img, dtype=np.uint16)
    out = (np.clip(img.astype(np.float64), lo, hi) - lo) / (hi - lo)
    return np.round(out * 65535).astype(np.uint16)


def aplicar_clahe(img, p=Parametros()):
    clahe = cv2.createCLAHE(clipLimit=p.clahe_clip, tileGridSize=p.clahe_tile)
    return clahe.apply(img)            # OpenCV soporta uint16


def aplicar_gauss(img, p=Parametros()):
    return cv2.GaussianBlur(img, p.gauss_kernel, p.gauss_sigma)


def preprocesar(img, p=Parametros()):
    """Pasos 4 a 6 del SRS sobre una matriz uint16. Determinista (RNF-06)."""
    if np.ptp(img) == 0:               # imagen constante: no hay contraste que realzar
        return np.zeros_like(img, dtype=np.uint16)
    return aplicar_gauss(aplicar_clahe(normalizar_percentiles(img, p), p), p)


def mapa_series(raw):
    """serie_uid -> ruta del .dcm, leyendo solo los encabezados."""
    mapa = {}
    for f in Path(raw).rglob('*.dcm'):
        if f.is_file():                # ignora carpetas llamadas *.dcm
            try:
                uid = str(pydicom.dcmread(f, stop_before_pixels=True).SeriesInstanceUID)
                mapa[uid] = f
            except Exception:
                pass
    return mapa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='data/raw')
    ap.add_argument('--csv', default='birads3_casos_v2.csv')
    ap.add_argument('--salida', default='data/procesadas_v2')
    ap.add_argument('--limite', type=int, default=None)
    a = ap.parse_args()

    uids = sorted(pd.read_csv(a.csv)['serie_uid'].dropna().unique())
    if a.limite:
        uids = uids[:a.limite]
    Path(a.salida).mkdir(parents=True, exist_ok=True)
    mapa = mapa_series(a.raw)
    print(f'Series a procesar: {len(uids)} | encontradas en disco: {len(set(uids) & set(mapa))}')

    filas = []
    for i, uid in enumerate(uids, 1):
        fila = {'serie_uid': uid, 'ruta_origen': None, 'ruta_salida': None, 'ok': False, 'error': ''}
        try:
            ruta = mapa[uid]
            fila['ruta_origen'] = str(ruta)
            img = leer_dicom(ruta)
            out = preprocesar(img)
            destino = Path(a.salida) / f'{uid}.png'
            cv2.imwrite(str(destino), out)             # PNG de 16 bits
            fila.update(ruta_salida=str(destino), ok=True, alto=out.shape[0], ancho=out.shape[1],
                        min_antes=int(img.min()), max_antes=int(img.max()),
                        min_despues=int(out.min()), max_despues=int(out.max()))
        except Exception as e:
            fila['error'] = str(e)[:120]
        filas.append(fila)
        if i % 50 == 0 or i == len(uids):
            print(f'  {i}/{len(uids)}')

    log = pd.DataFrame(filas)
    log.to_csv('procesamiento_log.csv', index=False)
    print(f'Procesadas OK: {int(log.ok.sum())} | con error: {int((~log.ok).sum())}')
    print('Log guardado en procesamiento_log.csv')


if __name__ == '__main__':
    main()