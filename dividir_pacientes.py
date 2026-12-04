"""
dividir_pacientes.py  --  Semana 8, jueves 1 oct (split por paciente)

Divide las 477 lesiones BI-RADS 3 sin que NINGUNA persona (participante P_xxxxx) quede en dos
conjuntos, y estratificando por tipo de lesion x clase (MASA/CALCIFICACION x BENIGNO/MALIGNO):
  - test (~20 %): RESERVADO. No se usa para entrenar ni para elegir hiperparametros hasta el corte 80 %.
  - dev  (~80 %): se reparte en 5 folds (0-4) para validacion cruzada.
Nota de diseno: con ~102 malignos, un 10 % de validacion fija tendria ~10 malignos (demasiado ruido),
por eso la validacion es cruzada dentro de dev (cada fold ~16 %).

Uso (desde birads3_project):  python3 dividir_pacientes.py
Salidas: split_lesiones.csv, participantes_test.txt
"""
import sys

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEMILLA = 42


def main():
    df = pd.read_csv('birads3_lesiones.csv')
    df['estrato'] = df['tipo_lesion'] + '|' + df['label']

    # 1) test: una de 5 partes (~20 %), agrupando por participante
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    idx_dev, idx_test = next(sgkf.split(df, df['estrato'], groups=df['participante']))
    df['conjunto'] = 'dev'
    df.loc[df.index[idx_test], 'conjunto'] = 'test'

    # 2) folds de validacion cruzada dentro de dev
    dev = df[df['conjunto'] == 'dev']
    sgkf2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    df['fold'] = -1
    for k, (_, idx_val) in enumerate(sgkf2.split(dev, dev['estrato'], groups=dev['participante'])):
        df.loc[dev.index[idx_val], 'fold'] = k

    # 3) Verificaciones (si algo falla, el script se detiene)
    dup = df.groupby('participante')['conjunto'].nunique()
    if (dup > 1).any():
        sys.exit(f'ERROR: {int((dup > 1).sum())} participantes aparecen en dev y test')
    dup_f = df[df.conjunto == 'dev'].groupby('participante')['fold'].nunique()
    if (dup_f > 1).any():
        sys.exit(f'ERROR: {int((dup_f > 1).sum())} participantes aparecen en mas de un fold')
    print('Verificacion de fuga: OK (ningun participante en dos conjuntos ni en dos folds)\n')

    # 4) Reporte
    tabla = (df.groupby('conjunto')
               .agg(lesiones=('lesion_id', 'count'), participantes=('participante', 'nunique'),
                    malignos=('label', lambda s: int((s == 'MALIGNO').sum()))))
    tabla['pct_lesiones'] = (100 * tabla['lesiones'] / len(df)).round(1)
    tabla['pct_maligno'] = (100 * tabla['malignos'] / tabla['lesiones']).round(1)
    print(tabla.to_string(), '\n')
    print('Por tipo de lesion y clase:')
    print(pd.crosstab([df['conjunto']], [df['tipo_lesion'], df['label']]).to_string(), '\n')
    print('Folds de validacion cruzada (dev):')
    print(pd.crosstab(df[df.conjunto == 'dev']['fold'], df[df.conjunto == 'dev']['label']).to_string())
    n_mal_test = int(((df.conjunto == 'test') & (df.label == 'MALIGNO')).sum())
    if n_mal_test < 15:
        print(f'\nAVISO: el test tiene solo {n_mal_test} malignos; los intervalos de confianza seran muy amplios.')

    cols = ['lesion_id', 'participante', 'tipo_lesion', 'patologia_original', 'label', 'conjunto', 'fold']
    df[cols].to_csv('split_lesiones.csv', index=False)
    pd.Series(sorted(df[df.conjunto == 'test']['participante'].unique())).to_csv(
        'participantes_test.txt', index=False, header=False)
    print('\nGuardados: split_lesiones.csv, participantes_test.txt')
    print('participantes_test.txt: EXCLUIR a estas personas del preentrenamiento (semana 10).')


if __name__ == '__main__':
    main()