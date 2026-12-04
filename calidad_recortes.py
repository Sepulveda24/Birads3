"""
calidad_recortes.py  --  Semana 8 (control de calidad de los recortes)  [v2]

Junta las señales de calidad de cada lesion y asigna una etiqueta de confianza, sin borrar nada:
  excluir          : recorte claramente erroneo (validacion efectiva < 0.2)
  revisar          : validacion efectiva < 0.6, relleno > 10 %, saturacion > 30 %, mascara reescalada
                     SIN verificar, o recorte tomado directo de CBIS-DDSM (fuente distinta)
  alta_confianza   : ninguna de las anteriores
'Validacion efectiva' = ncc de la plantilla (localizar_por_plantilla.py) cuando es >= 0.9, porque
verifica la ubicacion real; en otro caso, la correlacion con el recorte de CBIS-DDSM.
La columna 'reescalada' se conserva aparte: sigue siendo util como analisis de sensibilidad por posible
efecto de lote (las 15 mascaras reescaladas son casi todas malignas).

Uso (desde birads3_project):  python3 calidad_recortes.py
Salida: calidad_recortes.csv
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def main():
    les = pd.read_csv('birads3_lesiones.csv')[['lesion_id', 'tipo_lesion', 'label']]
    val = pd.read_csv('validacion_recortes.csv')[['lesion_id', 'correlacion']]
    inv = pd.read_csv('recortes_inventario.csv')[['lesion_id', 'mask_coincide_con_full']]
    log = pd.read_csv('recortes_log.csv')
    log = log[['lesion_id', 'ruta_salida', 'pct_relleno'] + (['fuente'] if 'fuente' in log else [])]
    spl = pd.read_csv('split_lesiones.csv')[['lesion_id', 'conjunto', 'fold']]
    df = les.merge(val, on='lesion_id').merge(inv, on='lesion_id').merge(log, on='lesion_id').merge(spl, on='lesion_id')
    if 'fuente' not in df:
        df['fuente'] = 'mascara'

    df['ncc_plantilla'] = np.nan
    if Path('correcciones_recortes.csv').exists():
        c = pd.read_csv('correcciones_recortes.csv')[['lesion_id', 'ncc']].rename(columns={'ncc': 'ncc_plantilla'})
        df = df.drop(columns='ncc_plantilla').merge(c, on='lesion_id', how='left')
    df['verificada_plantilla'] = df['ncc_plantilla'] >= 0.9
    df['validacion_efectiva'] = np.where(df['verificada_plantilla'], df['ncc_plantilla'], df['correlacion'])

    # Si el recorte viene directo de CBIS-DDSM, ya no depende de la mascara: su validacion es por construccion
    df.loc[df['fuente'] == 'cbis_crop', 'validacion_efectiva'] = np.nan

    sat = [100 * float((cv2.imread(p, cv2.IMREAD_UNCHANGED) == 65535).mean()) for p in df['ruta_salida']]
    df['pct_saturado'] = np.round(sat, 1)
    df['reescalada'] = ~df['mask_coincide_con_full']

    df['excluir'] = df['validacion_efectiva'] < 0.2
    df['f_validacion'] = df['validacion_efectiva'] < 0.6
    df['f_reescalada_sin_verificar'] = df['reescalada'] & ~df['verificada_plantilla']
    df['f_relleno'] = df['pct_relleno'] > 10
    df['f_saturado'] = df['pct_saturado'] > 30
    df['f_fuente_cbis'] = df['fuente'] == 'cbis_crop'
    flags = ['f_validacion', 'f_reescalada_sin_verificar', 'f_relleno', 'f_saturado', 'f_fuente_cbis']
    df['confianza'] = np.where(df['excluir'], 'excluir', np.where(df[flags].any(axis=1), 'revisar', 'alta_confianza'))

    print('Banderas (una lesion puede tener varias):')
    print(df[['excluir'] + flags].sum().to_string(), '\n')
    print('Fuente del recorte:', df['fuente'].value_counts().to_dict(), '\n')
    print('Confianza por clase:')
    print(pd.crosstab(df['confianza'], df['label'], margins=True).to_string(), '\n')
    print('Confianza por conjunto (test/dev):')
    print(pd.crosstab(df['confianza'], df['conjunto'], margins=True).to_string(), '\n')
    print('Malignos por conjunto y confianza:')
    m = df[df.label == 'MALIGNO']
    print(pd.crosstab(m['conjunto'], m['confianza']).to_string())
    print(f'\n% malignos por bandera (base {100 * (df.label == "MALIGNO").mean():.1f} %):')
    for nom, msk in {'reescalada (lote)': df.reescalada, **{k: df[k] for k in flags}}.items():
        if msk.sum():
            print(f'  {nom}: {int(msk.sum())} lesiones, {100 * (df[msk].label == "MALIGNO").mean():.1f} % malignos')

    cols = ['lesion_id', 'tipo_lesion', 'label', 'conjunto', 'fold', 'validacion_efectiva', 'verificada_plantilla',
            'reescalada', 'fuente', 'pct_relleno', 'pct_saturado', 'confianza']
    df[cols].to_csv('calidad_recortes.csv', index=False)
    print('\nGuardado: calidad_recortes.csv')


if __name__ == '__main__':
    main()