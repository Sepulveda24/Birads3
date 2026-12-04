"""
clasificar_recortes.py  --  Semana 8, miercoles 30 / jueves 1 (opcion B)

Despues de descargar las series de manifest_recortes.tcia, identifica para cada lesion
cual archivo es el RECORTE (imagen en grises) y cual es la MASCARA (imagen binaria),
SIN depender del nombre de la columna del CSV (pueden venir intercambiadas) ni de que
vengan en series distintas. Tambien calcula el rectangulo (bounding box) de cada mascara.

Ejecuta en la carpeta del proyecto:
  python3 clasificar_recortes.py --raw-recortes data/raw_recortes
Salida: recortes_inventario.csv  (una fila por lesion)
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom


def mapa_series(raiz):
    """serie_uid -> lista de .dcm (solo encabezados; ignora carpetas llamadas *.dcm)."""
    m = defaultdict(list)
    for f in Path(raiz).rglob('*.dcm'):
        if f.is_file():
            try:
                m[str(pydicom.dcmread(f, stop_before_pixels=True).SeriesInstanceUID)].append(f)
            except Exception:
                pass
    return m


def es_binaria(arr):
    return len(np.unique(arr)) <= 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='data/raw')
    ap.add_argument('--raw-recortes', default='data/raw_recortes')
    ap.add_argument('--lesiones', default='birads3_lesiones.csv')
    a = ap.parse_args()

    les = pd.read_csv(a.lesiones)
    full = mapa_series(a.raw)
    rec = mapa_series(a.raw_recortes)
    print(f'Series full: {len(full)} | series de recortes/mascaras en disco: {len(rec)}')

    filas = []
    for i, r in enumerate(les.itertuples(), 1):
        f = {'lesion_id': r.lesion_id, 'estado': 'ok'}
        try:
            # Dimensiones de la mamografia completa
            ruta_full = full[r.serie_uid_full][0]
            h = pydicom.dcmread(ruta_full, stop_before_pixels=True)
            f.update(full_alto=int(h.Rows), full_ancho=int(h.Columns))

            candidatos = []
            for uid in {r.serie_uid_crop, r.serie_uid_mask}:
                candidatos += rec.get(uid, [])
            mascaras, recortes = [], []
            for c in candidatos:
                arr = pydicom.dcmread(c).pixel_array
                (mascaras if es_binaria(arr) else recortes).append((c, arr))

            if len(mascaras) == 1 and len(recortes) == 1:
                (cm, am), (cr, ar) = mascaras[0], recortes[0]
                ys, xs = np.where(am > 0)
                f.update(ruta_mascara=str(cm), ruta_recorte=str(cr),
                         mask_alto=am.shape[0], mask_ancho=am.shape[1],
                         mask_coincide_con_full=(am.shape == (f['full_alto'], f['full_ancho'])),
                         recorte_alto=ar.shape[0], recorte_ancho=ar.shape[1],
                         bbox_y0=int(ys.min()), bbox_y1=int(ys.max()),
                         bbox_x0=int(xs.min()), bbox_x1=int(xs.max()),
                         bbox_alto=int(ys.max() - ys.min() + 1), bbox_ancho=int(xs.max() - xs.min() + 1),
                         area_roi_px=int(len(ys)))
            else:
                f['estado'] = f'revisar: {len(mascaras)} mascara(s), {len(recortes)} recorte(s)'
        except Exception as e:
            f['estado'] = f'error: {str(e)[:80]}'
        filas.append(f)
        if i % 100 == 0 or i == len(les):
            print(f'  {i}/{len(les)}')

    inv = pd.DataFrame(filas)
    inv.to_csv('recortes_inventario.csv', index=False)
    ok = inv[inv.estado == 'ok']
    print(f'\nLesiones OK: {len(ok)} de {len(inv)}')
    print(inv['estado'].value_counts().to_string())
    if len(ok):
        print(f'Mascaras con el mismo tamano que la mamografia: {int(ok.mask_coincide_con_full.sum())} de {len(ok)}')
        lado = ok[['bbox_alto', 'bbox_ancho']].max(axis=1)
        print('Lado mayor del rectangulo de la lesion (px): '
              f'mediana {int(lado.median())}, p90 {int(lado.quantile(.9))}, max {int(lado.max())}')
    print('Guardado: recortes_inventario.csv')


if __name__ == '__main__':
    main()