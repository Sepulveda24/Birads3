"""
localizar_por_plantilla.py  --  Semana 8 (corrige recortes mal ubicados por la mascara)  [v2]

Para las lesiones dudosas (correlacion < umbral, o mascara reescalada), busca DONDE esta realmente la
lesion en la mamografia preprocesada usando como plantilla la imagen recortada que trae CBIS-DDSM
(correlacion cruzada normalizada, a 1/F de escala).

Reglas (criterios de trabajo; ajustables con las opciones):
  - ncc >= --ncc-min (0.90): la plantilla se considera VERIFICADA. Si ademas se aleja de la mascara
    mas de --tolerancia-px (60), se corrige el centro (corregir = True).
  - ncc <  --ncc-min y la mascara dio correlacion baja: NO se puede verificar la ubicacion; la lesion
    se anota en fallback_cbis.txt para usar directamente el recorte de CBIS-DDSM (opcion B1).
Tambien reporta ncc_en_mascara: la coincidencia en el sitio que indica la mascara.

Uso (desde birads3_project):  python3 localizar_por_plantilla.py
Salidas: correcciones_recortes.csv, fallback_cbis.txt
Luego:  python3 generar_recortes.py --correcciones correcciones_recortes.csv --fallback-cbis fallback_cbis.txt
"""
import argparse

import cv2
import numpy as np
import pandas as pd
import pydicom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procesadas', default='data/procesadas_v2')
    ap.add_argument('--umbral-corr', type=float, default=0.6)
    ap.add_argument('--ncc-min', type=float, default=0.90)
    ap.add_argument('--tolerancia-px', type=float, default=60)
    a = ap.parse_args()

    inv = pd.read_csv('recortes_inventario.csv')
    val = pd.read_csv('validacion_recortes.csv')[['lesion_id', 'correlacion']]
    les = pd.read_csv('birads3_lesiones.csv')[['lesion_id', 'serie_uid_full']]
    df = inv[inv.estado == 'ok'].merge(val, on='lesion_id').merge(les, on='lesion_id')
    df['reescalada'] = ~df['mask_coincide_con_full']
    obj = df[(df.correlacion < a.umbral_corr) | df.reescalada]
    print(f'Lesiones a revisar: {len(obj)} (correlacion < {a.umbral_corr} o mascara reescalada)\n')

    filas = []
    for r in obj.to_dict('records'):
        f = {'lesion_id': r['lesion_id'], 'reescalada': r['reescalada'], 'correlacion_mascara': r['correlacion']}
        try:
            full = cv2.imread(f'{a.procesadas}/{r["serie_uid_full"]}.png', cv2.IMREAD_UNCHANGED).astype(np.float32)
            crop = pydicom.dcmread(r['ruta_recorte']).pixel_array.astype(np.float32)
            F = 4 if min(crop.shape) >= 100 else 2
            small = cv2.resize(full, None, fx=1 / F, fy=1 / F, interpolation=cv2.INTER_AREA)
            tpl = cv2.resize(crop, None, fx=1 / F, fy=1 / F, interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(small, tpl, cv2.TM_CCOEFF_NORMED)
            _, ncc, _, loc = cv2.minMaxLoc(res)
            cy_t, cx_t = (loc[1] + tpl.shape[0] / 2) * F, (loc[0] + tpl.shape[1] / 2) * F
            ry, rx = r['full_alto'] / r['mask_alto'], r['full_ancho'] / r['mask_ancho']
            cy_m, cx_m = (r['bbox_y0'] + r['bbox_y1'] + 1) / 2 * ry, (r['bbox_x0'] + r['bbox_x1'] + 1) / 2 * rx
            # coincidencia justo donde dice la mascara
            iy, ix = int(round(cy_m / F - tpl.shape[0] / 2)), int(round(cx_m / F - tpl.shape[1] / 2))
            ncc_m = float(res[iy, ix]) if (0 <= iy < res.shape[0] and 0 <= ix < res.shape[1]) else np.nan
            desp = float(np.hypot(cy_t - cy_m, cx_t - cx_m))
            f.update(cy_mascara=round(cy_m), cx_mascara=round(cx_m), cy=round(cy_t), cx=round(cx_t),
                     ncc=round(float(ncc), 3), ncc_en_mascara=round(ncc_m, 3) if ncc_m == ncc_m else np.nan,
                     desplazamiento_px=round(desp), dy=round(cy_t - cy_m), dx=round(cx_t - cx_m),
                     verificada=bool(ncc >= a.ncc_min),
                     corregir=bool(ncc >= a.ncc_min and desp > a.tolerancia_px))
        except Exception as e:
            f['error'] = str(e)[:80]
        filas.append(f)

    out = pd.DataFrame(filas)
    out.to_csv('correcciones_recortes.csv', index=False)
    cols = ['lesion_id', 'reescalada', 'correlacion_mascara', 'ncc', 'ncc_en_mascara', 'desplazamiento_px', 'dy', 'dx', 'corregir']
    print(out[[c for c in cols if c in out.columns]].sort_values('ncc', ascending=False).to_string(index=False))
    if 'ncc' in out:
        fb = out[(~out.verificada) & (out.correlacion_mascara < a.umbral_corr)]
        with open('fallback_cbis.txt', 'w') as fh:
            fh.write('\n'.join(fb.lesion_id) + ('\n' if len(fb) else ''))
        print(f'\nVerificadas por plantilla (ncc >= {a.ncc_min}): {int(out.verificada.sum())} | a corregir el centro: {int(out.corregir.sum())}')
        print(f'No verificables -> usar recorte de CBIS-DDSM (fallback_cbis.txt): {len(fb)}')
        for x in fb.itertuples():
            print(f'   {x.lesion_id}  ncc={x.ncc}')
    print('Guardado: correcciones_recortes.csv, fallback_cbis.txt')


if __name__ == '__main__':
    main()