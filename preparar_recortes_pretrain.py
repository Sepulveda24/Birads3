"""
preparar_recortes_pretrain.py  --  Semana 11 (preentrenamiento con CBIS-DDSM)

Para cada lesion de preentrenamiento_lesiones.csv (creado por preparar_preentrenamiento.py):
  1. busca en disco la mamografia completa y la mascara ROI (por Series UID, leyendo los encabezados),
  2. aplica TU pipeline (scripts/preprocesamiento_v2.preprocesar) a la mamografia completa,
  3. toma el rectangulo de la mascara, lo reescala si la mascara tiene otro tamano que la mamografia,
  4. recorta una VENTANA FIJA (por defecto 760 px, igual que --escala-fija 0.5 de generar_recortes.py),
     desplazandola si se sale de la imagen, y la reescala a tam x tam (380) en PNG de 16 bits.
Reusa caja_cuadrada, extraer_cuadrado y reescalar de generar_recortes.py: mismo procedimiento que tus recortes.
Es INCREMENTAL: puedes correrlo mientras siguen bajando lotes; lo ya hecho no se repite.

Uso (desde ~/birads3_project, con (tf) activo):
  python3 preparar_recortes_pretrain.py --raiz CARPETA1 CARPETA2 CARPETA3 --limite 6   # prueba rapida
  python3 preparar_recortes_pretrain.py --raiz CARPETA1 CARPETA2 CARPETA3 --procesos 3   # todo lo disponible
Salidas: data/recortes_pre/pre_#####.png, recortes_pre_log.csv, preentrenamiento_split.csv, indice_dicom_pre.csv
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

sys.path.insert(0, 'scripts')
sys.path.insert(0, '.')
from preprocesamiento_v2 import preprocesar, leer_dicom          # tu pipeline
from generar_recortes import caja_cuadrada, extraer_cuadrado, reescalar   # tu logica de recorte


def indexar(raices, ruta_indice):
    """serie_uid -> [archivos .dcm]. Incremental: solo lee encabezados de archivos nuevos."""
    conocidos = {}
    if Path(ruta_indice).exists():
        d = pd.read_csv(ruta_indice)
        conocidos = dict(zip(d.ruta, d.serie_uid))
    nuevos = 0
    for raiz in raices:
        if not Path(raiz).is_dir():
            sys.exit(f'No existe la carpeta {raiz}')
        for f in Path(raiz).rglob('*.dcm'):
            if not f.is_file() or str(f) in conocidos:
                continue
            try:
                conocidos[str(f)] = str(pydicom.dcmread(f, stop_before_pixels=True).SeriesInstanceUID)
                nuevos += 1
                if nuevos % 1000 == 0:
                    print(f'  indexando... {nuevos} archivos nuevos', flush=True)
            except Exception:
                pass                              # archivo aun incompleto: se reintenta en la siguiente corrida
    pd.DataFrame({'ruta': list(conocidos), 'serie_uid': list(conocidos.values())}).to_csv(ruta_indice, index=False)
    por_serie = {}
    for ruta, uid in conocidos.items():
        por_serie.setdefault(uid, []).append(ruta)
    return por_serie, nuevos


def leer_mascara(archivos):
    """Entre los archivos de la serie ROI, la mascara es el que tiene <= 3 valores distintos (el recorte tiene miles).
    El CSV de CBIS-DDSM a veces intercambia las rutas de recorte y mascara; asi no depende de cual es cual."""
    for f in archivos:
        arr = pydicom.dcmread(f).pixel_array
        if np.unique(arr[::16, ::16]).size <= 3:      # se mira una muestra: mucho mas rapido que ordenar 20 millones de pixeles
            return arr > 0
    raise ValueError('ninguna imagen de la serie ROI parece una mascara')


def procesar_mamografia(tarea):
    ruta_full, lesiones, o = tarea
    cv2.setNumThreads(1)
    filas, full = [], None
    for l in lesiones:
        f = {'lesion_id': l['lesion_id'], 'ok': False, 'error': ''}
        try:
            if full is None:
                full = preprocesar(leer_dicom(ruta_full))              # una vez por mamografia
            mask = leer_mascara(l['roi'])
            h, w = full.shape
            mh, mw = mask.shape
            ry, rx = h / mh, w / mw
            ys, xs = np.nonzero(mask)
            if len(ys) == 0:
                raise ValueError('mascara vacia')
            y0, y1 = ys.min() * ry, (ys.max() + 1) * ry - 1
            x0, x1 = xs.min() * rx, (xs.max() + 1) * rx - 1
            cy, cx, lado_bbox = caja_cuadrada(y0, y1, x0, x1, o['margen'])
            lado_caja = int(max(y1 - y0 + 1, x1 - x0 + 1))
            lado = o['ventana']
            if lado <= h:                                              # igual que generar_recortes.py
                cy = min(max(cy, lado / 2), h - lado / 2)
            if lado <= w:
                cx = min(max(cx, lado / 2), w - lado / 2)
            cuad, relleno = extraer_cuadrado(full, cy, cx, lado)
            out = reescalar(cuad, o['tam'])
            cv2.imwrite(str(Path(o['salida']) / f'{l["lesion_id"]}.png'), out)
            f.update(ok=True, cy=round(cy, 1), cx=round(cx, 1), lado_caja_px=lado_caja, lado_con_margen_px=lado_bbox,
                     ventana_px=lado, caja_excede_ventana=bool(lado_caja > lado), pct_relleno=round(100 * relleno, 1),
                     mascara_reescalada=bool(abs(ry - 1) > 0.001 or abs(rx - 1) > 0.001), full_alto=h, full_ancho=w)
        except Exception as e:
            f['error'] = str(e)[:120]
        filas.append(f)
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lesiones', default='preentrenamiento_lesiones.csv')
    ap.add_argument('--raiz', required=True, nargs='+', help='una o varias carpetas donde el NBIA Data Retriever dejo los DICOM')
    ap.add_argument('--faltantes', default='series_faltantes_pre.txt', help='Series UID que aun no estan en disco')
    ap.add_argument('--salida', default='data/recortes_pre')
    ap.add_argument('--ventana', type=int, default=760, help='lado de la ventana fija en px (760 = escala fija 0.5 a 380)')
    ap.add_argument('--tam', type=int, default=380)
    ap.add_argument('--margen', type=float, default=0.25)
    ap.add_argument('--procesos', type=int, default=3)
    ap.add_argument('--limite', type=int, default=None, help='procesar solo N mamografias (prueba)')
    ap.add_argument('--rehacer', action='store_true', help='rehacer recortes que ya existen')
    ap.add_argument('--indice', default='indice_dicom_pre.csv')
    ap.add_argument('--log', default='recortes_pre_log.csv')
    ap.add_argument('--split-salida', default='preentrenamiento_split.csv')
    a = ap.parse_args()

    df = pd.read_csv(a.lesiones)
    df['lesion_id'] = [f'pre_{i:05d}' for i in df.index]       # el id depende del orden: no regeneres el CSV a medias
    Path(a.salida).mkdir(parents=True, exist_ok=True)
    por_serie, nuevos = indexar(a.raiz, a.indice)
    print(f'DICOM indexados: {sum(len(v) for v in por_serie.values())} en {len(por_serie)} series (nuevos esta vez: {nuevos})')

    tareas, faltan, faltantes = {}, [], set()
    for r in df.itertuples():
        if (Path(a.salida) / f'{r.lesion_id}.png').exists() and not a.rehacer:
            continue
        full = por_serie.get(r.serie_completa, [])
        roi = sorted(set(por_serie.get(r.serie_recorte, []) + por_serie.get(r.serie_mascara, [])))
        if not full or not roi:
            faltan.append(r.lesion_id)
            if not full and isinstance(r.serie_completa, str):
                faltantes.add(r.serie_completa)
            if not roi:
                faltantes |= {x for x in (r.serie_recorte, r.serie_mascara) if isinstance(x, str)}
            continue
        tareas.setdefault(full[0], []).append({'lesion_id': r.lesion_id, 'roi': roi})
    Path(a.faltantes).write_text('\n'.join(sorted(faltantes)) + ('\n' if faltantes else ''))
    if faltantes:
        print(f'Series que faltan en disco: {len(faltantes)} (lista en {a.faltantes})')
    lista = [(ruta, les, {'ventana': a.ventana, 'tam': a.tam, 'margen': a.margen, 'salida': a.salida})
             for ruta, les in tareas.items()]
    if a.limite:
        lista = lista[:a.limite]
    print(f'Mamografias por procesar: {len(lista)} ({sum(len(t[1]) for t in lista)} lesiones) | '
          f'lesiones aun sin sus archivos en disco: {len(faltan)}')

    filas = []
    if lista:
        with Pool(a.procesos) as p:
            for i, res in enumerate(p.imap_unordered(procesar_mamografia, lista), 1):
                filas += res
                if i % 25 == 0 or i == len(lista):
                    print(f'  {i}/{len(lista)} mamografias')
        log = pd.DataFrame(filas)
        log.to_csv(a.log, index=False)
        ok = log[log.ok]
        print(f'\nRecortes generados: {len(ok)} de {len(log)} | errores: {len(log) - len(ok)}')
        if len(ok):
            print(f'Mascaras reescaladas: {int(ok.mascara_reescalada.sum())} | cajas mayores que la ventana: '
                  f'{int(ok.caja_excede_ventana.sum())} | con >10 % de relleno: {int((ok.pct_relleno > 10).sum())}')
        if len(log) > len(ok):
            print('Errores mas comunes:', log[~log.ok]['error'].value_counts().head(3).to_dict())

    hechos = {p.stem for p in Path(a.salida).glob('pre_*.png')}
    s = df[df.lesion_id.isin(hechos)].copy()
    s['y'] = s['etiqueta'].astype(int)
    s['label'] = np.where(s.y == 1, 'MALIGNO', 'BENIGNO')
    s[['lesion_id', 'participante', 'tipo', 'assessment', 'pathology', 'label', 'y', 'val']].to_csv(a.split_salida, index=False)
    print(f'\n{a.split_salida}: {len(s)} lesiones con recorte ({int(s.y.sum())} malignas, {s.participante.nunique()} participantes) '
          f'de {len(df)} previstas | validacion interna: {int(s.val.sum())}')


if __name__ == '__main__':
    main()
