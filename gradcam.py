"""
gradcam.py  --  Grad-CAM de los modelos de ESCALA FIJA sobre lesiones de DESARROLLO (fuera de fold). No toca la prueba.

Cada lesion se explica con el modelo del fold donde su participante quedo fuera. Produce:
  1. Una MEDIDA, para no depender de ejemplos elegidos a mano: el "enriquecimiento" = (fraccion de la activacion Grad-CAM que cae
     dentro de la caja de la lesion) / (fraccion del recorte que ocupa esa caja). 1 = activacion repartida por igual; > 1 = el mapa
     se concentra en la lesion; < 1 = mira otra parte (borde, tejido vecino). Mediana con IC por participante, por clase y por tipo.
  2. Figuras con una regla de seleccion declarada: los 4 casos mas extremos de cada grupo (verdaderos positivos con mayor probabilidad,
     falsos negativos con menor, falsos positivos con mayor, verdaderos negativos con menor) y 8 lesiones al azar (semilla 42).

Uso (desde ~/birads3_project, con (tf) activo y la GPU libre):
  python3 gradcam.py --modelo exp_escala_fija
  python3 gradcam.py --modelo exp_preentrenado_fijo
Salida: resultados/gradcam/<modelo>/gradcam_lesiones.csv, resumen_gradcam.txt y docs/gradcam_<modelo>_extremos.png / _azar.png
Limite: Grad-CAM muestra donde mira el modelo, no prueba que "razone" bien; con recortes_380 (escala variable) la caja ocupa casi
todo el recorte y la medida no aplica.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from prueba_unica import ic_percentil, remuestras      # noqa: E402

SPLIT, LOG_FIJO = 'split_lesiones.csv', 'recortes_log_fijo.csv'
INVENTARIO = 'recortes_inventario.csv'
TAM, FOLDS = 380, [0, 1, 2, 3, 4]


def cargar_modelo(exp, k):
    import tensorflow as tf
    from modelo import construir_modelo
    tf.keras.backend.clear_session()
    m, _ = construir_modelo(pesos='imagenet')  # igual que en el entrenamiento; load_weights sobrescribe todos los pesos
    m.load_weights(Path('resultados') / exp / f'pesos_fold{k}.weights.h5')
    return m


def calcular_cam(modelo, x):
    """x: (1, 380, 380, 3) float32 en 0-255. Devuelve (probabilidad, mapa de activacion de la ultima capa convolucional)."""
    import tensorflow as tf
    base = next(l for l in modelo.layers if isinstance(l, tf.keras.Model))             # EfficientNet-B4 anidada
    resto = modelo.layers[modelo.layers.index(base) + 1:]                              # pooling, dropout, Dense
    with tf.GradientTape() as cinta:
        conv = base(tf.convert_to_tensor(x), training=False)
        cinta.watch(conv)
        y = conv
        for capa in resto:
            y = capa(y, training=False)
        puntaje = y[:, 0]
    grad = cinta.gradient(puntaje, conv)
    pesos = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(pesos * conv, axis=-1))[0].numpy()
    return float(puntaje[0]), cam


def leer_x(ruta):
    img = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f'No encuentro {ruta}')
    return img, np.repeat(img.astype(np.float32)[..., None] * (255.0 / 65535.0), 3, axis=-1)[None]


def tabla(exp):
    sp, inv = pd.read_csv(SPLIT), pd.read_csv(INVENTARIO)
    lg = pd.read_csv(LOG_FIJO)[['lesion_id', 'cy', 'cx', 'ventana_px']]
    oof = pd.read_csv(Path('resultados') / exp / 'oof_predicciones.csv')[['lesion_id', 'fold', 'y', 'prob']]
    d = oof.merge(sp[['lesion_id', 'participante', 'tipo_lesion']], on='lesion_id').merge(inv, on='lesion_id').merge(lg, on='lesion_id', how='left')
    ry, rx = d.full_alto / d.mask_alto, d.full_ancho / d.mask_ancho
    esc = TAM / d.ventana_px
    oy, ox = d.cy - d.ventana_px / 2, d.cx - d.ventana_px / 2                       # origen del recorte en la mamografia
    d['by0'] = ((d.bbox_y0 * ry - oy) * esc).clip(0, TAM)
    d['by1'] = (((d.bbox_y1 + 1) * ry - oy) * esc).clip(0, TAM)
    d['bx0'] = ((d.bbox_x0 * rx - ox) * esc).clip(0, TAM)
    d['bx1'] = (((d.bbox_x1 + 1) * rx - ox) * esc).clip(0, TAM)
    return d


def enriquecimiento(cam_up, r):
    if not np.isfinite([r.by0, r.by1, r.bx0, r.bx1]).all() or r.by1 <= r.by0 or r.bx1 <= r.bx0 or cam_up.sum() <= 0:
        return np.nan, np.nan, np.nan
    dentro = cam_up[int(r.by0):int(np.ceil(r.by1)), int(r.bx0):int(np.ceil(r.bx1))].sum() / cam_up.sum()
    parte = ((r.by1 - r.by0) * (r.bx1 - r.bx0)) / (TAM * TAM)
    return float(dentro / parte), float(dentro), float(parte)


def figura(d, cams, ids, titulos, ruta, dir_rec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n, cols = len(ids), 4
    fig, ax = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(3.2 * cols, 3.4 * int(np.ceil(n / cols))), squeeze=False)
    for a in ax.ravel():
        a.axis('off')
    fila = d.set_index('lesion_id')
    for a, i, t in zip(ax.ravel(), ids, titulos):
        r = fila.loc[i]
        img, _ = leer_x(Path(dir_rec) / f'{i}.png')
        cam = cv2.resize(cams[i], (TAM, TAM), interpolation=cv2.INTER_LINEAR)
        a.imshow(img, cmap='gray')
        a.imshow(cam / (cam.max() + 1e-8), cmap='jet', alpha=0.4)
        if np.isfinite([r.by0, r.by1, r.bx0, r.bx1]).all():
            a.add_patch(plt.Rectangle((r.bx0, r.by0), r.bx1 - r.bx0, r.by1 - r.by0, fill=False, edgecolor='lime', linewidth=1.5))
        a.set_title(f'{t}\n{i} {r.tipo_lesion}  p={r.prob:.2f}', fontsize=7)
    plt.tight_layout()
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(ruta, dpi=110)
    plt.close()


def resumir(d, rng):
    filas = []
    grupos = {'todas': d.index == d.index, 'malignas': d.y == 1, 'benignas': d.y == 0,
              'masas': d.tipo_lesion == 'MASA', 'calcificaciones': d.tipo_lesion == 'CALCIFICACION'}
    for nombre, m in grupos.items():
        s = d[m & d.enriquecimiento.notna()].reset_index(drop=True)
        if s.empty:
            continue
        meds = [np.median(s.enriquecimiento.values[i]) for i in remuestras(s.participante.values, 5000, rng)]
        lo, hi = ic_percentil(meds)
        filas.append((nombre, len(s), float(np.median(s.enriquecimiento)), lo, hi, float((s.enriquecimiento > 1).mean()),
                      float(s.parte_caja.median())))
    return filas


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--modelo', required=True)
    ap.add_argument('--dir', default='data/recortes_fijo')
    a = ap.parse_args(argv)
    d = tabla(a.modelo)
    if d.cy.isna().all():
        sys.exit('recortes_log_fijo.csv no trae los centros de los recortes; no se puede ubicar la caja de la lesion.')
    d['enriquecimiento'], d['frac_dentro'], d['parte_caja'] = np.nan, np.nan, np.nan
    cams, prob_gc = {}, {}
    for k in FOLDS:
        sub = d[d.fold == k]
        if sub.empty:
            continue
        modelo = cargar_modelo(a.modelo, k)
        for r in sub.itertuples():
            _, x = leer_x(Path(a.dir) / f'{r.lesion_id}.png')
            p, cam = calcular_cam(modelo, x)
            cams[r.lesion_id], prob_gc[r.lesion_id] = cam, p
            e, dentro, parte = enriquecimiento(cv2.resize(cam, (TAM, TAM), interpolation=cv2.INTER_LINEAR), r)
            d.loc[r.Index, ['enriquecimiento', 'frac_dentro', 'parte_caja']] = e, dentro, parte
        print(f'  fold {k}: {len(sub)} lesiones', flush=True)
    dif = np.abs(d.lesion_id.map(prob_gc) - d.prob)
    d['prob_gradcam'], d['dif_prob'] = d.lesion_id.map(prob_gc), dif
    salida = Path('resultados/gradcam') / a.modelo
    salida.mkdir(parents=True, exist_ok=True)
    d.drop(columns=[c for c in d.columns if c.startswith(('ruta_', 'mask_', 'full_', 'bbox_', 'recorte_'))]).to_csv(salida / 'gradcam_lesiones.csv', index=False)

    rng = np.random.default_rng(42)
    n_mal = int((dif > 0.01).sum())
    txt = [f'Modelo {a.modelo} | {len(d)} lesiones de desarrollo | CONTROL: diferencia entre la probabilidad calculada aqui y la del archivo fuera de fold: '
           f'mediana {dif.median():.4f}, p95 {dif.quantile(0.95):.4f}, maxima {dif.max():.4f}; lesiones con diferencia > 0.01: {n_mal} de {len(d)}',
           'Enriquecimiento = fraccion de activacion dentro de la caja / fraccion del recorte que ocupa la caja (1 = uniforme, > 1 = concentrada en la lesion)']
    for nombre, n, med, lo, hi, mayor1, parte in resumir(d, rng):
        txt.append(f'  {nombre:16s} n={n:3d} | mediana {med:5.2f} (IC {lo:.2f}-{hi:.2f}) | {100 * mayor1:3.0f} % con enriquecimiento > 1 | la caja ocupa {100 * parte:.0f} % del recorte (mediana)')
    ext = []
    for nombre, m, asc in (('Verdadero positivo (mayor prob.)', d.y == 1, False), ('Falso negativo (menor prob.)', d.y == 1, True),
                           ('Falso positivo (mayor prob.)', d.y == 0, False), ('Verdadero negativo (menor prob.)', d.y == 0, True)):
        s = d[m].sort_values('prob', ascending=asc).head(4)
        ext += [(i, nombre) for i in s.lesion_id]
    figura(d, cams, [i for i, _ in ext], [t for _, t in ext], f'docs/gradcam_{a.modelo}_extremos.png', a.dir)
    azar = d.sample(8, random_state=42).lesion_id.tolist()
    figura(d, cams, azar, [f'Azar (y={int(d.set_index("lesion_id").loc[i, "y"])})' for i in azar], f'docs/gradcam_{a.modelo}_azar.png', a.dir)
    if n_mal:
        txt.insert(1, f'ATENCION: {n_mal} lesiones no reproducen la probabilidad original. NO interpretes estos mapas hasta resolverlo (ver dif_prob en gradcam_lesiones.csv).')
    (salida / 'resumen_gradcam.txt').write_text('\n'.join(txt), encoding='utf-8')
    print('\n' + '\n'.join(txt) + f'\n\nFiguras: docs/gradcam_{a.modelo}_extremos.png y docs/gradcam_{a.modelo}_azar.png')


if __name__ == '__main__':
    main()
