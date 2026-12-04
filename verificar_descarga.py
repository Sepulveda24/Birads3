"""
verificar_descarga.py  --  Semana 7, jueves 24 sep   (v2: ignora carpetas y crea inventario)
1) Revisa que TODAS las series de birads3_casos_v2.csv estan en data/raw.
   Lee el Series UID dentro de cada .dcm, asi no depende del nombre de las carpetas.
2) Genera inventario_dicom.csv (un renglon por archivo) como evidencia del entregable.

Ejecuta en la carpeta del proyecto:  python3 verificar_descarga.py
(requiere: pip install pydicom pandas)
"""
from pathlib import Path
from collections import Counter
import pandas as pd
import pydicom

RAW = Path('data/raw')
esperadas = set(pd.read_csv('birads3_casos_v2.csv')['serie_uid'].dropna())

def campo(ds, nombre):
    v = getattr(ds, nombre, None)
    return str(v) if v is not None else None

filas, corruptos = [], []
# is_file(): en la descarga hay CARPETAS cuyo nombre termina en .dcm; no son archivos
archivos = [f for f in RAW.rglob('*.dcm') if f.is_file()]
for f in archivos:
    try:
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        filas.append({
            'archivo': str(f),
            'serie_uid': campo(ds, 'SeriesInstanceUID'),
            'patient_id_dicom': campo(ds, 'PatientID'),
            'filas': campo(ds, 'Rows'),
            'columnas': campo(ds, 'Columns'),
            'bits_stored': campo(ds, 'BitsStored'),
            'fotometria': campo(ds, 'PhotometricInterpretation'),
            'lateralidad': campo(ds, 'ImageLaterality') or campo(ds, 'Laterality'),
            'vista': campo(ds, 'ViewPosition'),
        })
    except Exception as e:
        corruptos.append((str(f), str(e)[:60]))

inv = pd.DataFrame(filas)
inv['en_csv'] = inv['serie_uid'].isin(esperadas)
inv.to_csv('inventario_dicom.csv', index=False)

encontradas = set(inv['serie_uid'])
faltan = sorted(esperadas - encontradas)
print(f'Archivos .dcm leidos: {len(archivos)}')
print(f'Series esperadas: {len(esperadas)} | encontradas: {len(esperadas & encontradas)} | faltan: {len(faltan)}')
print(f'Archivos que NO estan en el CSV (sobrantes): {int((~inv["en_csv"]).sum())}')
print(f'BitsStored: {dict(Counter(inv["bits_stored"]))}')
print(f'Archivos ilegibles: {len(corruptos)}')
print('Dimensiones mas comunes (filas x columnas):',
      (inv['filas'] + ' x ' + inv['columnas']).value_counts().head(3).to_dict())
if faltan:
    Path('series_faltantes.txt').write_text('\n'.join(faltan) + '\n')
    print('-> Guardadas en series_faltantes.txt (vuelve a descargarlas)')
if corruptos:
    print('Primeros ilegibles:', corruptos[:3])
print('Inventario guardado en inventario_dicom.csv')