"""
filtrar_birads3_v2.py  --  Semana 7, martes 22 sep
Amplia filtrar_birads3.py: ahora lee masas Y calcificaciones de CBIS-DDSM,
conserva la patologia original sin fusionar y genera la tabla antes/despues.

Coloca en la misma carpeta los 4 CSV de TCIA:
  mass_case_description_train_set.csv   mass_case_description_test_set.csv
  calc_case_description_train_set.csv   calc_case_description_test_set.csv
Ejecuta:  python3 filtrar_birads3_v2.py
"""
import sys
from pathlib import Path

import pandas as pd

CARPETA = Path('.')
ARCHIVOS = {
    ('MASA', 'train'): 'mass_case_description_train_set.csv',
    ('MASA', 'test'): 'mass_case_description_test_set.csv',
    ('CALCIFICACION', 'train'): 'calc_case_description_train_set.csv',
    ('CALCIFICACION', 'test'): 'calc_case_description_test_set.csv',
}
MANIFEST_VIEJO = CARPETA / 'manifest_birads3.tcia'
# Control: lo que dio el script original (solo masas)
ESPERADO_MASAS = {'lesiones': 364, 'BENIGNO': 315, 'MALIGNO': 49}


def cargar():
    """Lee los 4 CSV, normaliza nombres de columna y marca tipo y conjunto."""
    partes = []
    for (tipo, conjunto), nombre in ARCHIVOS.items():
        ruta = CARPETA / nombre
        if not ruta.exists():
            sys.exit(f'Falta {nombre}. Descargalo de TCIA y ponlo en esta carpeta.')
        df = pd.read_csv(ruta)
        # 'breast density' / 'breast_density' cambia entre archivos: se unifica
        df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
        df['tipo_lesion'] = tipo
        df['conjunto_original'] = conjunto
        partes.append(df)
    return pd.concat(partes, ignore_index=True)


def serie_uid(ruta):
    """Ruta DICOM: carpeta / Study UID / Series UID / 000000.dcm"""
    partes = str(ruta).strip().split('/')
    return partes[2] if len(partes) >= 3 else None


def preparar(df):
    df['assessment'] = pd.to_numeric(df['assessment'], errors='coerce')
    df = df[df['assessment'] == 3].copy()
    # Identificador de la persona (una persona tiene varios patient_id en TCIA)
    df['participante'] = df['patient_id'].str.extract(r'(P_\d+)')[0]
    # Patologia original SIN fusionar + etiqueta binaria para el modelo
    df['patologia_original'] = df['pathology'].str.strip().str.upper()
    df['label'] = df['patologia_original'].apply(
        lambda x: 'MALIGNO' if x == 'MALIGNANT' else 'BENIGNO')
    df['image_file_path'] = df['image_file_path'].str.strip()
    df['serie_uid'] = df['image_file_path'].apply(serie_uid)
    return df


def fila(nombre, d):
    return {
        'conjunto': nombre,
        'lesiones': len(d),
        'participantes': d['participante'].nunique(),
        'series_unicas': d['serie_uid'].nunique(),
        'BENIGN': int((d['patologia_original'] == 'BENIGN').sum()),
        'BENIGN_WITHOUT_CALLBACK': int(
            (d['patologia_original'] == 'BENIGN_WITHOUT_CALLBACK').sum()),
        'MALIGNANT': int((d['patologia_original'] == 'MALIGNANT').sum()),
        'pct_maligno': round(100 * (d['label'] == 'MALIGNO').mean(), 1) if len(d) else 0,
    }


def main():
    df = preparar(cargar())
    masas = df[df['tipo_lesion'] == 'MASA']
    calc = df[df['tipo_lesion'] == 'CALCIFICACION']

    # 1) Control: las masas solas deben reproducir el resultado de la semana 3
    ok = (len(masas) == ESPERADO_MASAS['lesiones']
          and (masas['label'] == 'BENIGNO').sum() == ESPERADO_MASAS['BENIGNO']
          and (masas['label'] == 'MALIGNO').sum() == ESPERADO_MASAS['MALIGNO'])
    print('Control masas (esperado 364 / 315 / 49):',
          'OK' if ok else 'REVISAR, no coincide con la semana 3')

    # 2) Tabla antes / despues
    tabla = pd.DataFrame([
        fila('ANTES: solo masas', masas),
        fila('Solo calcificaciones', calc),
        fila('DESPUES: masas + calcificaciones', df),
    ])
    print('\n', tabla.to_string(index=False))
    tabla.to_csv('resumen_antes_despues.csv', index=False)

    # 3) Revision de duplicados: una imagen puede traer masa y calcificacion
    por_imagen = df.groupby('image_file_path')
    ambas = (por_imagen['tipo_lesion'].nunique() > 1).sum()
    conflicto = (por_imagen['label'].nunique() > 1).sum()
    print(f'\nImagenes con masa Y calcificacion BI-RADS 3: {ambas}')
    print(f'  de ellas con etiquetas benigno/maligno distintas: {conflicto}')
    if conflicto:
        print('  -> Decide cual etiqueta usar para esas imagenes (ver birads3_casos_v2.csv)')

    # 4) Series nuevas respecto a la descarga de la semana 3
    series = set(df['serie_uid'].dropna())
    if MANIFEST_VIEJO.exists():
        viejas = {l.strip() for l in MANIFEST_VIEJO.read_text().splitlines()
                  if l.strip().startswith('1.')}
        nuevas = sorted(series - viejas)
        Path('series_nuevas.txt').write_text('\n'.join(nuevas) + '\n')
        print(f'\nSeries ya descargadas: {len(series & viejas)}')
        print(f'Series NUEVAS por descargar: {len(nuevas)}  (guardadas en series_nuevas.txt)')
    else:
        print('\n(No encontre manifest_birads3.tcia; no se calculan series nuevas.)')

    # 5) Archivo final: conserva descriptores utiles para analisis posterior
    cols = ['participante', 'patient_id', 'tipo_lesion', 'conjunto_original',
            'left_or_right_breast', 'image_view', 'abnormality_id', 'assessment',
            'patologia_original', 'label', 'subtlety', 'breast_density',
            'mass_shape', 'mass_margins', 'calc_type', 'calc_distribution',
            'image_file_path', 'serie_uid']
    df[[c for c in cols if c in df.columns]].to_csv('birads3_casos_v2.csv', index=False)
    print('\nGuardados: birads3_casos_v2.csv, resumen_antes_despues.csv')


if __name__ == '__main__':
    main()
    



'''import pandas as pd
d = pd.read_csv("birads3_casos.csv")
pac = d.groupby("patient_id")["label"].agg(lambda s: "MALIGNO" if (s=="MALIGNO").any() else "BENIGNO")
print(pac.value_counts())
print("pacientes con lesiones mixtas:", (d.groupby("patient_id")["label"].nunique() > 1).sum())
print("imágenes con etiquetas contradictorias:", (d.groupby("uid_imagen")["label"].nunique() > 1).sum())
'''
"""filtrar_birads3.py
Filtra los casos BI-RADS 3 de CBIS-DDSM (masas), genera birads3_casos.csv
y los manifests de TCIA. Ejecutar desde la raíz del proyecto.

import pandas as pd

TRAIN = "mass_case_description_train_set.csv"
TEST = "mass_case_description_test_set.csv"
MANIFEST_OK = "manifest_birads3.tcia"  # el que ya te funcionó (se reutiliza su cabecera)
RUTAS = {  # columna del CSV -> nombre de la columna con el Series UID
    "image file path": "uid_imagen",
    "cropped image file path": "uid_recorte",
    "ROI mask file path": "uid_mascara",
}


def series_uid(ruta):
    partes = str(ruta).strip().split("/")
    return partes[2] if len(partes) >= 3 else None


def escribir_manifest(uids, salida):
    with open(MANIFEST_OK) as f:
        cabecera = [l.rstrip("\n") for l in f if "=" in l]
    with open(salida, "w") as f:
        f.write("\n".join(cabecera) + "\n")
        f.write("\n".join(sorted(uids)) + "\n")
    print(f"{salida}: {len(uids)} series")


def main():
    train = pd.read_csv(TRAIN).assign(origen="train")
    test = pd.read_csv(TEST).assign(origen="test")
    todo = pd.concat([train, test], ignore_index=True)
    df = todo[todo["assessment"] == 3].copy()

    # Etiqueta binaria; se conserva pathology para no perder BENIGN_WITHOUT_CALLBACK
    df["label"] = df["pathology"].eq("MALIGNANT").map({True: "MALIGNO", False: "BENIGNO"})
    for col, nueva in RUTAS.items():
        if col in df.columns:
            df[nueva] = df[col].apply(series_uid)

    df.to_csv("birads3_casos.csv", index=False)

    print(f"Filas totales: {len(todo)} | pacientes: {todo['patient_id'].nunique()}")
    print("Distribución de assessment:\n", todo["assessment"].value_counts().sort_index())
    print(f"\nBI-RADS 3: {len(df)} filas | {df['patient_id'].nunique()} pacientes "
          f"| {df['uid_imagen'].nunique()} imágenes (series)")
    print(df.groupby("origen")["pathology"].value_counts())
    print(df["label"].value_counts())

    escribir_manifest(df["uid_imagen"].dropna().unique(), "manifest_birads3_imagenes.tcia")
    extra = set()
    for c in ("uid_recorte", "uid_mascara"):
        if c in df.columns:
            extra |= set(df[c].dropna())
    if extra:
        escribir_manifest(extra, "manifest_birads3_recortes_mascaras.tcia")


if __name__ == "__main__":
    main()


"""
'''
import pandas as pd
import os
import pandas as pd

import pandas as pd







import pandas as pd

df = pd.read_csv('birads3_casos.csv')

def extraer_series_uid(ruta):
    partes = str(ruta).split('/')
    if len(partes) >= 3:
        return partes[2].replace('/000000.dcm', '')
    return None

df['series_uid'] = df['image file path'].apply(extraer_series_uid)
series_unicos = df['series_uid'].dropna().unique()

# Generar manifest
with open('manifest_birads3.tcia', 'w') as f:
    f.write('downloadServerUrl=https://services.cancerimagingarchive.net/nbia-download/servlet/NBIADataRetriever\n')
    f.write('includeAnnotation=true\n')
    f.write('noOfrRetry=4\n')
    f.write('dataServer=\n')
    f.write('applicationVersion=4.0\n')
    f.write('authServerUrl=https://services.cancerimagingarchive.net/nbia-download/servlet/NBIADataRetriever\n')
    f.write('includeAnnotation=true\n')
    for uid in series_unicos:
        f.write(uid + '\n')

print(f'Manifest generado con {len(series_unicos)} series')
print('Archivo: manifest_birads3.tcia')

'''



'''
import pandas as pd

df = pd.read_csv('birads3_casos.csv')

# Extraer Series UID de la ruta
def extraer_series_uid(ruta):
    partes = str(ruta).split('/')
    if len(partes) >= 3:
        return partes[2].replace('/000000.dcm', '')
    return None

df['series_uid'] = df['image file path'].apply(extraer_series_uid)
series_unicos = df['series_uid'].dropna().unique()

print(f'Total Series UIDs: {len(series_unicos)}')
print(series_unicos[0])
'''

'''
import pandas as pd

df = pd.read_csv('birads3_casos.csv')

# Sacar las rutas de las imágenes BI-RADS 3
rutas = df['image file path'].dropna().tolist()

print(f'Total imágenes a descargar: {len(rutas)}')
print(rutas[0])
'''

'''
import pandas as pd
df = pd.read_csv('birads3_casos.csv')
ids = df['patient_id'].unique()
print(f'Total pacientes únicos BI-RADS 3: {len(ids)}')
print(ids[:10])  # primeros 10

'''





"""
import pandas as pd
# Cargar los CSV
train = pd.read_csv('mass_case_description_train_set.csv')
test  = pd.read_csv('mass_case_description_test_set.csv')

# Filtrar solo BI-RADS 3
train3 = train[train['assessment'] == 3]
test3  = test[test['assessment'] == 3]

# Unir los dos
birads3 = pd.concat([train3, test3], ignore_index=True)

# Simplificar pathology — benigno o maligno
birads3['label'] = birads3['pathology'].apply(
    lambda x: 'MALIGNO' if x == 'MALIGNANT' else 'BENIGNO'
)

# Guardar CSV filtrado
birads3.to_csv('birads3_casos.csv', index=False)

print(f'Total casos BI-RADS 3: {len(birads3)}')
print(birads3['label'].value_counts())
print('\nArchivo guardado: birads3_casos.csv')
"""