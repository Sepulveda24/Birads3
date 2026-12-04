"""
validar_recortes.py  --  Semana 8, martes 29 (evidencia de validacion de los recortes)

Comprueba de forma AUTOMATICA, para las 477 lesiones, que nuestro recorte cae donde esta la lesion,
comparandolo con la imagen recortada que trae CBIS-DDSM para esa misma lesion:
  A) Geometria: el tamano de la caja de la mascara (corregida de escala) debe parecerse al tamano
     de la imagen recortada de CBIS-DDSM (cociente cercano a 1).
  B) Contenido: la region de la caja, tomada de la mamografia preprocesada, debe correlacionar con
     el recorte de CBIS-DDSM (ambos a 64x64, z-score, correlacion de Pearson).
No usa umbrales magicos: reporta la distribucion y muestra las 12 lesiones con peor coincidencia para
revisarlas a ojo.

Uso (desde birads3_project):  python3 validar_recortes.py
Salidas: validacion_recortes.csv, docs/figura_validacion_peores.png
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

N = 64


def z(a):
    a = a.astype(np.float64)
    return (a - a.mean()) / (a.std() + 1e-9)


def main():
    inv = pd.read_csv('recortes_inventario.csv')
    les = pd.read_csv('birads3_lesiones.csv')[['lesion_id', 'serie_uid_full', 'tipo_lesion', 'label']]
    df = inv[inv.estado == 'ok'].merge(les, on='lesion_id')

    filas, parches = [], {}
    for i, r in enumerate(df.to_dict('records'), 1):
        f = {'lesion_id': r['lesion_id'], 'tipo_lesion': r['tipo_lesion'], 'label': r['label']}
        try:
            ry, rx = r['full_alto'] / r['mask_alto'], r['full_ancho'] / r['mask_ancho']
            y0, y1 = int(r['bbox_y0'] * ry), int((r['bbox_y1'] + 1) * ry)
            x0, x1 = int(r['bbox_x0'] * rx), int((r['bbox_x1'] + 1) * rx)
            # A) geometria
            f['cociente_alto'] = round(r['recorte_alto'] / (y1 - y0), 3)
            f['cociente_ancho'] = round(r['recorte_ancho'] / (x1 - x0), 3)
            # B) contenido
            full = cv2.imread(f'data/procesadas_v2/{r["serie_uid_full"]}.png', cv2.IMREAD_UNCHANGED)
            propio = full[max(y0, 0):y1, max(x0, 0):x1]
            cbis = pydicom.dcmread(r['ruta_recorte']).pixel_array
            a = cv2.resize(propio.astype(np.float32), (N, N), interpolation=cv2.INTER_AREA)
            b = cv2.resize(cbis.astype(np.float32), (N, N), interpolation=cv2.INTER_AREA)
            f['correlacion'] = round(float(np.corrcoef(z(a).ravel(), z(b).ravel())[0, 1]), 3)
            parches[r['lesion_id']] = (propio, cbis)
        except Exception as e:
            f['error'] = str(e)[:80]
        filas.append(f)
        if i % 100 == 0 or i == len(df):
            print(f'  {i}/{len(df)}')

    out = pd.DataFrame(filas)
    out.to_csv('validacion_recortes.csv', index=False)
    ok = out.dropna(subset=['correlacion'])
    print(f'\nLesiones evaluadas: {len(ok)} de {len(out)}')
    for c in ('cociente_alto', 'cociente_ancho'):
        dentro = ((ok[c] > 0.9) & (ok[c] < 1.1)).mean() * 100
        print(f'{c}: mediana {ok[c].median():.3f} | dentro de 0.9-1.1: {dentro:.1f} %')
    print(f'Correlacion con el recorte de CBIS-DDSM: mediana {ok.correlacion.median():.2f} | '
          f'p10 {ok.correlacion.quantile(.1):.2f} | min {ok.correlacion.min():.2f}')
    print('Correlacion mediana por tipo:', ok.groupby('tipo_lesion').correlacion.median().round(2).to_dict())

    peores = ok.nsmallest(12, 'correlacion')
    print('\nLas 12 lesiones con peor coincidencia (revisar en la figura):')
    print(peores[['lesion_id', 'cociente_alto', 'cociente_ancho', 'correlacion']].to_string(index=False))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(peores), 2, figsize=(5, 2.4 * len(peores)), squeeze=False)
    for k, lid in enumerate(peores.lesion_id):
        propio, cbis = parches[lid]
        ax[k, 0].imshow(propio, cmap='gray'); ax[k, 0].set_title(f'{lid} - nuestro', fontsize=6)
        ax[k, 1].imshow(cbis, cmap='gray'); ax[k, 1].set_title('recorte CBIS-DDSM', fontsize=6)
        ax[k, 0].axis('off'); ax[k, 1].axis('off')
    plt.tight_layout()
    Path('docs').mkdir(exist_ok=True)
    plt.savefig('docs/figura_validacion_peores.png', dpi=100)
    print('\nGuardados: validacion_recortes.csv, docs/figura_validacion_peores.png')


if __name__ == '__main__':
    main()