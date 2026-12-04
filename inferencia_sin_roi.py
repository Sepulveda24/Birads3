"""
inferencia_sin_roi.py  --  que pasa cuando el modelo NO recibe la ubicacion de la lesion (ventana deslizante)

Desliza una ventana FIJA sobre la mamografia completa ya preprocesada (misma escala fija que recortes_fijo: ventana de 760 px
reducida a 380), puntua cada ventana con el modelo y toma el MAXIMO por imagen. NO usa la prueba: solo imagenes de desarrollo.

  python3 inferencia_sin_roi.py cbis --modelo exp_escala_fija
      Cada imagen se puntua con el modelo del fold donde su participante quedo FUERA (como en las predicciones fuera de fold).
      Mide: AUC por imagen sin ROI frente al AUC por imagen con ROI ideal (misma unidad), y cuantas veces la ventana mas
      sospechosa cae sobre la lesion maligna. Escribe resultados/sin_roi/<modelo>/cbis_imagenes.csv y resumen_cbis.txt.
  python3 inferencia_sin_roi.py externo --modelo exp_escala_fija --raiz ~/datos/mammomx/B3 --ventana 472
      Mammo-MX B3 (sin patologia, 0.07 mm/px). La ventana equivale a la de 760 px de CBIS-DDSM (43.5 um): 760*0.0435/0.07 = 472 px.
      Repite con --ventana 456 y --ventana 543 (escaneres de 42 y 50 um) como analisis de sensibilidad.
      Usa el umbral de 85 % de sensibilidad fijado en las imagenes de CBIS-DDSM (modo cbis) y reporta que proporcion de B3 queda
      marcada, con cada uno de los 5 modelos de fold. Mammo-MX no tiene patologia: es una tasa de marcados, no una especificidad.
Reanudable: si se interrumpe, al repetir el comando continua en el fold que falta.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
sys.path.insert(0, '.')
from preprocesamiento_v2 import leer_dicom, preprocesar                                    # noqa: E402
from prueba_unica import auc, ic_percentil, remuestras, sens_esp, umbral_85, wilson        # noqa: E402

SPLIT, LESIONES, INVENTARIO = 'split_lesiones.csv', 'birads3_lesiones.csv', 'recortes_inventario.csv'
SAL, FOLDS, TAM = Path('resultados/sin_roi'), [0, 1, 2, 3, 4], 380


# ------------------------------------------------------------------ ventanas
def posiciones(alto, ancho, w, paso):
    def eje(n):
        xs = list(range(0, max(n - w, 0) + 1, paso))
        return xs + ([max(n - w, 0)] if xs[-1] != max(n - w, 0) else [])
    return [(y, x) for y in eje(alto) for x in eje(ancho)]


def filtrar_tejido(img, pos, w, minimo):
    img8 = (img >> 8).astype(np.uint8)
    umbral, _ = cv2.threshold(img8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    integral = cv2.integral((img8 > umbral).astype(np.uint8))
    ys, xs = np.array([p[0] for p in pos]), np.array([p[1] for p in pos])
    fr = (integral[ys + w, xs + w] - integral[ys, xs + w] - integral[ys + w, xs] + integral[ys, xs]) / float(w * w)
    ok = fr >= minimo
    return [p for p, k in zip(pos, ok) if k] if ok.any() else pos      # sin tejido detectable: usa todas


def lote_ventanas(img, pos, w):
    """(n, 380, 380, 3) float32 en 0-255, igual que datos._a_modelo."""
    v = np.stack([cv2.resize(img[y:y + w, x:x + w], (TAM, TAM), interpolation=cv2.INTER_AREA) for y, x in pos])
    return np.repeat(v.astype(np.float32)[..., None] * (255.0 / 65535.0), 3, axis=-1)


def puntuar(predictor, img, w, paso, minimo):
    pos = filtrar_tejido(img, posiciones(*img.shape, w, paso), w, minimo)
    p = predictor(lote_ventanas(img, pos, w))
    i = int(np.argmax(p))
    return float(p[i]), pos[i][0] + w / 2, pos[i][1] + w / 2, len(pos)


def paso_px(a):
    return max(int(a.ventana * a.paso), 1)


def cargar_predictor(exp, k):
    import tensorflow as tf
    from modelo import construir_modelo
    tf.keras.backend.clear_session()                   # nombres de capa iguales a los del entrenamiento
    m, _ = construir_modelo(pesos='imagenet')  # igual que en el entrenamiento; load_weights sobrescribe todos los pesos
    m.load_weights(Path('resultados') / exp / f'pesos_fold{k}.weights.h5')
    return lambda x: m.predict(x, batch_size=16, verbose=0).ravel()


# ------------------------------------------------------------------ modo cbis
def tabla_imagenes():
    sp, les, inv = pd.read_csv(SPLIT), pd.read_csv(LESIONES), pd.read_csv(INVENTARIO)
    d = (les[['lesion_id', 'participante', 'serie_uid_full', 'tipo_lesion', 'label']]
         .merge(sp[['lesion_id', 'conjunto', 'fold']], on='lesion_id')
         .merge(inv[['lesion_id', 'full_alto', 'full_ancho', 'mask_alto', 'mask_ancho', 'bbox_y0', 'bbox_y1', 'bbox_x0', 'bbox_x1']], on='lesion_id'))
    d = d[d['conjunto'] == 'dev'].copy()                # la prueba NO se toca en este analisis
    d['y'] = (d['label'] == 'MALIGNO').astype(int)
    d['cy'] = (d.bbox_y0 + d.bbox_y1 + 1) / 2 * d.full_alto / d.mask_alto
    d['cx'] = (d.bbox_x0 + d.bbox_x1 + 1) / 2 * d.full_ancho / d.mask_ancho
    return d


def modo_cbis(a):
    d = tabla_imagenes()
    salida = SAL / a.modelo
    salida.mkdir(parents=True, exist_ok=True)
    imgs = d.groupby('serie_uid_full').agg(participante=('participante', 'first'), fold=('fold', 'first'), y_img=('y', 'max'),
                                           n_lesiones=('y', 'size')).reset_index()
    filas = []
    for k in FOLDS:
        sub = imgs[imgs.fold == k]
        if sub.empty:
            continue
        predictor = cargar_predictor(a.modelo, k)
        for r in sub.itertuples():
            ruta = Path(a.procesadas) / f'{r.serie_uid_full}.png'
            img = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
            if img is None:
                sys.exit(f'No encuentro {ruta}')
            s, cy, cx, n = puntuar(predictor, img, a.ventana, paso_px(a), a.min_tejido)
            mal = d[(d.serie_uid_full == r.serie_uid_full) & (d.y == 1)]
            acierto = bool(((abs(mal.cy - cy) <= a.ventana / 2) & (abs(mal.cx - cx) <= a.ventana / 2)).any()) if len(mal) else np.nan
            filas.append({'serie_uid_full': r.serie_uid_full, 'participante': r.participante, 'fold': k, 'y_img': r.y_img,
                          'n_lesiones': r.n_lesiones, 'score_max': s, 'top_cy': cy, 'top_cx': cx, 'n_ventanas': n,
                          'ventana_top_sobre_lesion_maligna': acierto})
        print(f'  fold {k}: {len(sub)} imagenes', flush=True)
    r = pd.DataFrame(filas)
    oof = pd.read_csv(Path('resultados') / a.modelo / 'oof_predicciones.csv')[['lesion_id', 'prob']]
    ideal = (d[['lesion_id', 'serie_uid_full']].merge(oof, on='lesion_id').groupby('serie_uid_full')['prob'].max()
             .rename('score_roi_ideal').reset_index())
    r = r.merge(ideal, on='serie_uid_full', how='left')
    r.to_csv(salida / 'cbis_imagenes.csv', index=False)

    y, sin, con, part = r.y_img.values.astype(int), r.score_max.values, r.score_roi_ideal.values, r.participante.values
    rng = np.random.default_rng(42)
    d_sin, d_con, d_dif = [], [], []
    for idx in remuestras(part, 5000, rng):
        x, z = auc(y[idx], sin[idx]), auc(y[idx], con[idx])
        d_sin.append(x), d_con.append(z), d_dif.append(z - x)
    (l1, h1), (l2, h2), (l3, h3) = ic_percentil(d_sin), ic_percentil(d_con), ic_percentil(d_dif)
    t = umbral_85(y, sin)
    s_, e_ = sens_esp(y, sin, t)
    mal = r[r.y_img == 1]
    ac = mal.ventana_top_sobre_lesion_maligna.astype(float)
    txt = [f'Modelo {a.modelo} | {len(r)} imagenes de desarrollo ({int(y.sum())} con lesion maligna) | ventana {a.ventana} px, paso {paso_px(a)}',
           f'AUC por imagen CON ROI ideal (mejor puntaje de sus lesiones, fuera de fold): {auc(y, con):.3f} (IC {l2:.3f}-{h2:.3f})',
           f'AUC por imagen SIN ROI (ventana deslizante):                              {auc(y, sin):.3f} (IC {l1:.3f}-{h1:.3f})',
           f'Costo de no conocer la ubicacion (con - sin): {auc(y, con) - auc(y, sin):+.3f} (IC {l3:.3f} a {h3:.3f})',
           f'Umbral de 85 % de sensibilidad por imagen (sin ROI): {t:.3f} -> sensibilidad {s_:.3f}, especificidad {e_:.3f}',
           f'La ventana mas sospechosa cae sobre una lesion maligna en {int(ac.sum())} de {len(ac)} imagenes malignas ({100 * ac.mean():.0f} %)']
    (salida / 'resumen_cbis.txt').write_text('\n'.join(txt), encoding='utf-8')
    print('\n' + '\n'.join(txt))
    print(f'\nSiguiente: python3 inferencia_sin_roi.py externo --modelo {a.modelo} --raiz ~/datos/mammomx/B3 --ventana 472')


# ------------------------------------------------------------------ modo externo
def es_dicom(f):
    """Un DICOM trae la marca 'DICM' en los bytes 128-131, tenga o no extension .dcm (los de Mammo-MX no la tienen)."""
    try:
        with open(f, 'rb') as fh:
            fh.seek(128)
            return fh.read(4) == b'DICM'
    except OSError:
        return False


def _procesar(args):
    ruta, destino = args
    cv2.setNumThreads(1)
    try:
        cv2.imwrite(str(destino), preprocesar(leer_dicom(ruta)))
        return ''
    except Exception as e:
        return f'{ruta.name}: {str(e)[:80]}'


def modo_externo(a):
    salida = SAL / a.modelo
    ref = salida / 'cbis_imagenes.csv'
    if not ref.exists():
        sys.exit(f'Falta {ref}. Corre antes: python3 inferencia_sin_roi.py cbis --modelo {a.modelo}')
    cb = pd.read_csv(ref)
    t = umbral_85(cb.y_img.values.astype(int), cb.score_max.values)
    carpeta = Path(a.procesadas_externo)
    carpeta.mkdir(parents=True, exist_ok=True)
    archivos = sorted(f for f in Path(a.raiz).expanduser().rglob('*') if f.is_file() and es_dicom(f))
    if not archivos:
        sys.exit(f'No se encontraron archivos DICOM en {a.raiz} (se buscan por su encabezado, con o sin extension .dcm).')
    if a.limite:
        archivos = archivos[:a.limite]
    nuevos = [(f, carpeta / f'{f.stem}.png') for f in archivos if not (carpeta / f'{f.stem}.png').exists()]
    print(f'Imagenes B3: {len(archivos)} | por preprocesar: {len(nuevos)} | umbral (CBIS, 85 % de sensibilidad): {t:.3f}', flush=True)
    if nuevos:
        with Pool(a.procesos) as p:
            errores = [e for e in p.imap_unordered(_procesar, nuevos) if e]
        if errores:
            sys.exit(f'Errores al preprocesar: {errores[:3]}')
    destino = salida / f'externo_v{a.ventana}.csv'
    nombres = [f.stem for f in archivos]
    r = None
    if destino.exists():                              # se reanuda SOLO si es el mismo conjunto de imagenes y no esta vacio
        previo = pd.read_csv(destino, dtype={'imagen': str})
        if len(previo) and list(previo.imagen) == nombres:
            r = previo
    if r is None:
        r = pd.DataFrame({'imagen': nombres})
    for k in FOLDS:
        if f'score_fold{k}' in r.columns and r[f'score_fold{k}'].notna().all():
            continue
        predictor = cargar_predictor(a.modelo, k)
        r[f'score_fold{k}'] = [puntuar(predictor, cv2.imread(str(carpeta / f'{i}.png'), cv2.IMREAD_UNCHANGED), a.ventana,
                                       paso_px(a), a.min_tejido)[0] for i in r.imagen]
        r.to_csv(destino, index=False)
        print(f'  fold {k} listo', flush=True)
    marcados = [(r[f'score_fold{k}'] >= t).mean() for k in FOLDS]
    n = len(r)
    ref_fp = 1 - e_cbis(cb, t)
    lo, hi = wilson(round(np.mean(marcados) * n), n)
    txt = [f'Mammo-MX B3, modelo {a.modelo}, ventana {a.ventana} px | {n} imagenes | umbral {t:.3f} (85 % de sensibilidad en CBIS-DDSM)',
           f'Proporcion de B3 marcada: media {100 * np.mean(marcados):.1f} % (IC de Wilson de la media {100 * lo:.1f}-{100 * hi:.1f} %), '
           f'por modelo de fold: ' + ', '.join(f'{100 * m:.1f} %' for m in marcados),
           f'Referencia: en las imagenes de CBIS-DDSM la tasa de marcados entre las benignas es {100 * ref_fp:.1f} % (1 - especificidad)',
           'Mammo-MX no tiene patologia ni seguimiento: es una TASA DE MARCADOS, no una especificidad (hasta ~2 % de B3 puede ser maligno).']
    (salida / f'resumen_externo_v{a.ventana}.txt').write_text('\n'.join(txt), encoding='utf-8')
    print('\n' + '\n'.join(txt))


def e_cbis(cb, t):
    y = cb.y_img.values.astype(int)
    return sens_esp(y, cb.score_max.values, t)[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for nombre in ('cbis', 'externo'):
        s = sub.add_parser(nombre)
        s.add_argument('--modelo', required=True, help='experimento con pesos por fold, p. ej. exp_escala_fija')
        s.add_argument('--ventana', type=int, default=760 if nombre == 'cbis' else 472)
        s.add_argument('--min-tejido', type=float, default=0.2, help='fraccion minima de tejido en una ventana para puntuarla')
        s.add_argument('--paso', type=float, default=0.5, help='paso de la ventana como fraccion de su lado (0.5 = 50 %% de traslape; 0.25 es 4 veces mas lento)')
    sub.choices['cbis'].add_argument('--procesadas', default='data/procesadas_v2')
    ex = sub.choices['externo']
    ex.add_argument('--raiz', required=True)
    ex.add_argument('--procesadas-externo', default='data/procesadas_mammomx')
    ex.add_argument('--procesos', type=int, default=3)
    ex.add_argument('--limite', type=int, default=None)
    a = ap.parse_args(argv)
    {'cbis': modo_cbis, 'externo': modo_externo}[a.cmd](a)


if __name__ == '__main__':
    main()
