"""
ablacion_preprocesamiento.py  --  que aporta cada paso del preprocesamiento (analisis SOLO de desarrollo)

Reprocesa las 438 mamografias BI-RADS 3 con variantes del pipeline y genera, con TU generar_recortes.py
(misma escala fija 0.5, mismas correcciones de centro y mismos recortes de respaldo), un conjunto de recortes por variante.
No toca la prueba, no cambia los modelos congelados y no sirve para elegir el modelo final.

Variantes (declaradas de antemano):
  completo          percentil 1-99 -> CLAHE -> Gaussiano     (control: se ENTRENA tambien, como exp_abl_completo; las demas variantes
                                                              se comparan contra el, no contra el experimento hecho en la Mac)
  sin_percentil     min-max en lugar de percentil 1-99 -> CLAHE -> Gaussiano
  sin_clahe         percentil 1-99 -> Gaussiano
  sin_gauss         percentil 1-99 -> CLAHE
  minimo            solo percentil 1-99
  percentil_tejido  percentil 1-99 calculado solo sobre el tejido (umbral de Otsu) -> CLAHE -> Gaussiano

Uso (desde ~/birads3_project, con (tf) activo):
  python3 ablacion_preprocesamiento.py --variantes completo        # solo el control: mide cuanto difiere de tus recortes de la Mac
  python3 ablacion_preprocesamiento.py                              # todas
Salida: data/procesadas_abl_<v>/, data/recortes_abl_<v>/, recortes_log_abl_<v>.csv, docs/figura_abl_<v>.png
Despues, para cada variante:  python3 entrenar_cv.py --nombre exp_abl_<v> --dir data/recortes_abl_<v>
"""
import argparse
import sys
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
sys.path.insert(0, '.')
from preprocesamiento_v2 import (Parametros, aplicar_clahe, aplicar_gauss, leer_dicom, mapa_series,   # noqa: E402
                                 normalizar_percentiles)

P = Parametros()


def _guarda(f):
    def g(img):
        if np.ptp(img) == 0:                       # igual que preprocesar(): imagen constante
            return np.zeros_like(img, dtype=np.uint16)
        return f(img)
    return g


def minmax(img):
    lo, hi = float(img.min()), float(img.max())
    return np.round((img.astype(np.float64) - lo) / (hi - lo) * 65535).astype(np.uint16)


def percentil_sobre_tejido(img):
    img8 = (img >> 8).astype(np.uint8)
    umbral, _ = cv2.threshold(img8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mascara = img8 > umbral
    if mascara.sum() < 1000:                       # sin tejido detectable: usa toda la imagen
        mascara = np.ones(img.shape, bool)
    lo, hi = np.percentile(img[mascara], (P.percentil_bajo, P.percentil_alto))
    if hi <= lo:
        return np.zeros_like(img, dtype=np.uint16)
    out = (np.clip(img.astype(np.float64), lo, hi) - lo) / (hi - lo)
    return np.round(out * 65535).astype(np.uint16)


VARIANTES = {
    'completo': _guarda(lambda x: aplicar_gauss(aplicar_clahe(normalizar_percentiles(x, P), P), P)),
    'sin_percentil': _guarda(lambda x: aplicar_gauss(aplicar_clahe(minmax(x), P), P)),
    'sin_clahe': _guarda(lambda x: aplicar_gauss(normalizar_percentiles(x, P), P)),
    'sin_gauss': _guarda(lambda x: aplicar_clahe(normalizar_percentiles(x, P), P)),
    'minimo': _guarda(lambda x: normalizar_percentiles(x, P)),
    'percentil_tejido': _guarda(lambda x: aplicar_gauss(aplicar_clahe(percentil_sobre_tejido(x), P), P)),
}


def _tarea(args):
    uid, ruta, v, destino = args
    cv2.setNumThreads(1)
    try:
        cv2.imwrite(str(destino), VARIANTES[v](leer_dicom(ruta)))
        return uid, ''
    except Exception as e:
        return uid, str(e)[:100]


def procesar_variante(v, uids, mapa, a):
    carpeta = Path(f'data/procesadas_abl_{v}')
    carpeta.mkdir(parents=True, exist_ok=True)
    tareas = [(u, mapa[u], v, carpeta / f'{u}.png') for u in uids if u in mapa and (a.rehacer or not (carpeta / f'{u}.png').exists())]
    print(f'[{v}] mamografias por procesar: {len(tareas)} (ya hechas: {len(uids) - len(tareas)})', flush=True)
    errores = []
    if tareas:
        with get_context("spawn").Pool(a.procesos) as pool:
            for i, (uid, err) in enumerate(pool.imap_unordered(_tarea, tareas), 1):
                if err:
                    errores.append((uid, err))
                if i % 100 == 0 or i == len(tareas):
                    print(f'  {i}/{len(tareas)}', flush=True)
    if errores:
        sys.exit(f'[{v}] errores al preprocesar: {errores[:3]}')
    return carpeta


def hacer_recortes(v):
    import generar_recortes as gr
    gr.preprocesar = VARIANTES[v]     # tambien afecta a los 4 recortes de respaldo de CBIS-DDSM (usan preprocesar())
    argv = ['generar_recortes.py', '--procesadas', f'data/procesadas_abl_{v}', '--salida', f'data/recortes_abl_{v}',
            '--escala-fija', '0.5', '--log', f'recortes_log_abl_{v}.csv', '--figura', f'docs/figura_abl_{v}.png']
    if Path('correcciones_recortes.csv').exists():
        argv += ['--correcciones', 'correcciones_recortes.csv']
    if Path('fallback_cbis.txt').exists():
        argv += ['--fallback-cbis', 'fallback_cbis.txt']
    sys.argv = argv
    gr.main()


def estadisticas(pares, titulo):
    medias, maximos, iguales, omitidos = [], [], 0, 0
    for ra, rb in pares:
        a, b = cv2.imread(str(ra), cv2.IMREAD_UNCHANGED), cv2.imread(str(rb), cv2.IMREAD_UNCHANGED)
        if a is None or b is None or a.shape != b.shape:
            omitidos += 1
            continue
        d = np.abs(a.astype(np.int32) - b.astype(np.int32))
        medias.append(float(d.mean()))
        maximos.append(int(d.max()))
        iguales += int(d.max() == 0)
    if not medias:
        print(f'{titulo}: no hay pares comparables (omitidos: {omitidos})')
        return
    print(f'{titulo}: {len(medias)} pares | identicos: {iguales} | no comparables: {omitidos}')
    print(f'   diferencia absoluta media por imagen (de 65535): mediana {np.median(medias):.1f}, p95 {np.percentile(medias, 95):.1f}, '
          f'maxima {max(medias):.1f} | maximo de un pixel: {max(maximos)}   (1 nivel de 8 bits = 257 niveles de 16 bits)')


def comparar_con_original(v, uids):
    print()
    estadisticas([(Path(f'data/procesadas_abl_{v}') / f'{u}.png', Path('data/procesadas_v2') / f'{u}.png') for u in uids],
                 f'Mamografias preprocesadas "{v}" contra data/procesadas_v2')
    estadisticas([(p, Path(f'data/recortes_abl_{v}') / p.name) for p in sorted(Path('data/recortes_fijo').glob('*.png'))],
                 f'Recortes "{v}" contra data/recortes_fijo')
    print('Si las mamografias preprocesadas casi coinciden pero los recortes no, la diferencia esta en el recorte; si ya difieren '
          'las mamografias, es el preprocesamiento (version de OpenCV o CPU distinta a la Mac). Por eso el control se entrena aparte.')


def verificar_respaldos():
    """Los recortes de respaldo leen archivos de data/raw_recortes: se comprueba ANTES de procesar."""
    if not Path('fallback_cbis.txt').exists():
        return
    ids = Path('fallback_cbis.txt').read_text().split()
    inv = pd.read_csv('recortes_inventario.csv').set_index('lesion_id')
    faltan = [str(inv.loc[i, 'ruta_recorte']) for i in ids if i in inv.index and not Path(str(inv.loc[i, 'ruta_recorte'])).exists()]
    if faltan:
        sys.exit('Faltan estos archivos de CBIS-DDSM (recortes de respaldo):\n  ' + '\n  '.join(faltan) +
                 '\nCopialos desde la Mac conservando la misma ruta relativa dentro de birads3_project.')


def completar_desde_fijo(v):
    """Ultimo recurso: los recortes de respaldo que no se pudieron generar se copian de data/recortes_fijo."""
    import shutil
    destino = Path(f'data/recortes_abl_{v}')
    faltan = [p for p in sorted(Path('data/recortes_fijo').glob('*.png')) if not (destino / p.name).exists()]
    for p in faltan:
        shutil.copy(p, destino / p.name)
    if faltan:
        print(f'[{v}] AVISO: {len(faltan)} recortes copiados de data/recortes_fijo (llevan el preprocesamiento COMPLETO, no el de la '
              f'variante; declaralo como desviacion): {[p.stem for p in faltan]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variantes', nargs='+', default=list(VARIANTES), choices=list(VARIANTES))
    ap.add_argument('--raw', default='data/raw')
    ap.add_argument('--csv', default='birads3_casos_v2.csv')
    ap.add_argument('--procesos', type=int, default=3)
    ap.add_argument('--rehacer', action='store_true')
    ap.add_argument('--respaldo-desde-fijo', action='store_true',
                    help='si faltan los archivos de data/raw_recortes de los recortes de respaldo, copia esos recortes de data/recortes_fijo')
    a = ap.parse_args()
    uids = sorted(pd.read_csv(a.csv)['serie_uid'].dropna().unique())
    mapa = mapa_series(a.raw)
    print(f'Series: {len(uids)} | encontradas en disco: {len(set(uids) & set(mapa))}')
    if len(set(uids) & set(mapa)) < len(uids):
        sys.exit('Faltan mamografias en data/raw; no se puede hacer la ablacion completa.')
    if a.respaldo_desde_fijo:
        print('AVISO: --respaldo-desde-fijo: los recortes de respaldo sin archivo se copiaran de data/recortes_fijo.')
    else:
        verificar_respaldos()
    for v in a.variantes:
        procesar_variante(v, uids, mapa, a)
        hacer_recortes(v)
        if a.respaldo_desde_fijo:
            completar_desde_fijo(v)
        if v == 'completo' and Path('data/recortes_fijo').exists():
            comparar_con_original(v, uids)
    print('\nListo. Entrena cada variante (una linea por variante):')
    for v in a.variantes:
        print(f'  python3 entrenar_cv.py --nombre exp_abl_{v} --dir data/recortes_abl_{v}')


if __name__ == '__main__':
    main()
