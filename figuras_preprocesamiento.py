"""
figuras_preprocesamiento.py  --  Semana 8, martes 29 (evidencia visual del preprocesamiento)

Figura con 10 casos: mamografia ORIGINAL (DICOM, escalada solo para verse), mamografia PREPROCESADA
y los histogramas de intensidad antes/despues. Tambien resume el log de procesamiento.

Uso (desde birads3_project):  python3 figuras_preprocesamiento.py
Salidas: docs/figura_preprocesamiento.png
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom


def main():
    log = pd.read_csv('procesamiento_log.csv')
    ok = log[log.ok]
    print(f'Series procesadas: {len(ok)} de {len(log)} | errores: {len(log) - len(ok)}')
    print(f'Rango tras el pipeline (min-max): {int(ok.min_despues.min())} - {int(ok.max_despues.max())} (16 bits = 0-65535)')
    print(f'Imagen mas pequena: {int((ok.alto * ok.ancho).min()):,} px | mas grande: {int((ok.alto * ok.ancho).max()):,} px')

    les = pd.read_csv('birads3_lesiones.csv')[['serie_uid_full', 'tipo_lesion', 'label']].drop_duplicates('serie_uid_full')
    m = ok.merge(les, left_on='serie_uid', right_on='serie_uid_full')
    muestra = []
    for _, g in m.groupby(['tipo_lesion', 'label']):
        muestra += g.sample(min(3, len(g)), random_state=1).to_dict('records')
    muestra = muestra[:10]

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(muestra), 3, figsize=(9, 2.8 * len(muestra)), squeeze=False)
    for k, r in enumerate(muestra):
        antes = pydicom.dcmread(r['ruta_origen']).pixel_array.astype(np.float32)
        despues = cv2.imread(r['ruta_salida'], cv2.IMREAD_UNCHANGED)
        lo, hi = np.percentile(antes, (0.5, 99.5))
        ax[k, 0].imshow(antes, cmap='gray', vmin=lo, vmax=hi)
        ax[k, 0].set_title(f'Original - {r["tipo_lesion"]} {r["label"]}', fontsize=7)
        ax[k, 1].imshow(despues, cmap='gray')
        ax[k, 1].set_title('Preprocesada (percentil 1-99 + CLAHE + Gauss)', fontsize=7)
        tejido_a, tejido_d = antes[antes > antes.min()], despues[despues > 0]
        ax[k, 2].hist(tejido_a.ravel(), bins=100, alpha=.6, label='antes', density=True)
        ax[k, 2].hist(tejido_d.ravel(), bins=100, alpha=.6, label='despues', density=True)
        ax[k, 2].set_title('Histograma de intensidad', fontsize=7)
        ax[k, 2].legend(fontsize=6)
        ax[k, 2].tick_params(labelsize=6)
        ax[k, 0].axis('off'); ax[k, 1].axis('off')
    plt.tight_layout()
    Path('docs').mkdir(exist_ok=True)
    plt.savefig('docs/figura_preprocesamiento.png', dpi=100)
    print('Guardado: docs/figura_preprocesamiento.png')


if __name__ == '__main__':
    main()