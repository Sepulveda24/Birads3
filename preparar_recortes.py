"""
preparar_recortes.py  --  Semana 8, miercoles 30 sep (opcion B: ROI ideal de CBIS-DDSM)

Reconstruye la tabla A NIVEL DE LESION (una fila por lesion BI-RADS 3) con los tres
tipos de serie que CBIS-DDSM asocia a cada una:
  - serie_uid_full : mamografia completa (ya descargada)
  - serie_uid_crop : serie de la columna 'cropped image file path'
  - serie_uid_mask : serie de la columna 'ROI mask file path'
y genera el manifest para descargar las series nuevas.

Ejecuta en la carpeta del proyecto (con los 4 CSV de TCIA y manifest_birads3.tcia):
  python3 preparar_recortes.py
Salidas: birads3_lesiones.csv, series_recortes.txt, manifest_recortes.tcia
"""
import sys
from pathlib import Path
import pandas as pd

ARCHIVOS = {
    ('MASA', 'train'): 'mass_case_description_train_set.csv',
    ('MASA', 'test'): 'mass_case_description_test_set.csv',
    ('CALCIFICACION', 'train'): 'calc_case_description_train_set.csv',
    ('CALCIFICACION', 'test'): 'calc_case_description_test_set.csv',
}
MANIFEST_VIEJO = Path('manifest_birads3.tcia')


def uid(ruta):
    """Ruta DICOM: carpeta / Study UID / Series UID / archivo.dcm  (strip: hay saltos de linea)"""
    p = str(ruta).strip().split('/')
    return p[2] if len(p) >= 3 else None


def main():
    partes = []
    for (tipo, conjunto), nombre in ARCHIVOS.items():
        if not Path(nombre).exists():
            sys.exit(f'Falta {nombre}')
        d = pd.read_csv(nombre)
        d.columns = [c.strip().lower().replace(' ', '_') for c in d.columns]
        d['tipo_lesion'], d['conjunto_original'] = tipo, conjunto
        partes.append(d)
    df = pd.concat(partes, ignore_index=True)
    df['assessment'] = pd.to_numeric(df['assessment'], errors='coerce')
    df = df[df['assessment'] == 3].copy()

    df['participante'] = df['patient_id'].str.extract(r'(P_\d+)')[0]
    df['patologia_original'] = df['pathology'].str.strip().str.upper()
    df['label'] = df['patologia_original'].apply(lambda x: 'MALIGNO' if x == 'MALIGNANT' else 'BENIGNO')
    df['lesion_id'] = (df['tipo_lesion'].str[0] + '_' + df['patient_id'] + '_' +
                       df['left_or_right_breast'] + '_' + df['image_view'] + '_' +
                       df['abnormality_id'].astype(str))
    df['serie_uid_full'] = df['image_file_path'].apply(uid)
    df['serie_uid_crop'] = df['cropped_image_file_path'].apply(uid)
    df['serie_uid_mask'] = df['roi_mask_file_path'].apply(uid)

    cols = ['lesion_id', 'participante', 'patient_id', 'tipo_lesion', 'conjunto_original',
            'left_or_right_breast', 'image_view', 'abnormality_id', 'patologia_original', 'label',
            'subtlety', 'serie_uid_full', 'serie_uid_crop', 'serie_uid_mask']
    df[[c for c in cols if c in df.columns]].to_csv('birads3_lesiones.csv', index=False)

    # Control y diagnostico
    print(f'Lesiones BI-RADS 3: {len(df)}  (esperado 477)  | lesion_id unicos: {df["lesion_id"].nunique()}')
    print(f'Sin serie crop: {df["serie_uid_crop"].isna().sum()} | sin serie mask: {df["serie_uid_mask"].isna().sum()}')
    misma = (df['serie_uid_crop'] == df['serie_uid_mask']).sum()
    print(f'Lesiones donde crop y mask apuntan a la MISMA serie: {misma}')

    nuevas = set(df['serie_uid_crop'].dropna()) | set(df['serie_uid_mask'].dropna())
    ya = set(df['serie_uid_full'].dropna())
    nuevas -= ya
    print(f'Series nuevas a descargar (crop + mask, unicas): {len(nuevas)}')
    Path('series_recortes.txt').write_text('\n'.join(sorted(nuevas)) + '\n')

    if MANIFEST_VIEJO.exists():
        enc = [l for l in MANIFEST_VIEJO.read_text().splitlines() if l.strip() and not l.strip().startswith('1.')]
        Path('manifest_recortes.tcia').write_text('\n'.join(enc + sorted(nuevas)) + '\n')
        print('Guardado: manifest_recortes.tcia')
    else:
        print('No encontre manifest_birads3.tcia: no se genero el manifest.')


if __name__ == '__main__':
    main()