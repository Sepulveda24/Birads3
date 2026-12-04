"""
generar_recortes.py  --  Semana 8, martes 29 / miercoles 30 (opcion B2)

Para cada lesion: toma el rectangulo de la mascara ROI, lo corrige si la mascara esta a otra
escala que la mamografia, agrega margen de contexto, lo vuelve CUADRADO (sin deformar),
lo recorta de la mamografia YA PREPROCESADA (data/procesadas_v2) y lo reescala a tam x tam.
Salida: PNG de 16 bits por lesion + recortes_log.csv + figura de validacion.

Requisitos previos: preprocesamiento_v2.py ya corrido sobre las 438 series y recortes_inventario.csv.
Uso (desde birads3_project):
  python3 generar_recortes.py --limite 6          # prueba rapida
  python3 generar_recortes.py                      # las 477 lesiones
  python3 generar_recortes.py --tam 224 --salida data/recortes_224   # variante 224
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

sys.path.insert(0, 'scripts')
from preprocesamiento_v2 import preprocesar  # mismo pipeline que el resto


def caja_cuadrada(y0, y1, x0, x1, margen, lado_min=64):
    """Rectangulo (inclusive) -> centro y lado del cuadrado con margen."""
    cy, cx = (y0 + y1 + 1) / 2, (x0 + x1 + 1) / 2
    lado = max(y1 - y0 + 1, x1 - x0 + 1) * (1 + 2 * margen)
    return cy, cx, int(round(max(lado, lado_min)))


def extraer_cuadrado(img, cy, cx, lado):
    """Recorta un cuadrado lado x lado centrado en (cy, cx); lo que cae fuera de la imagen se rellena con 0."""
    h, w = img.shape
    y0, x0 = int(round(cy - lado / 2)), int(round(cx - lado / 2))
    lienzo = np.zeros((lado, lado), dtype=img.dtype)
    ya, yb = max(y0, 0), min(y0 + lado, h)
    xa, xb = max(x0, 0), min(x0 + lado, w)
    if yb > ya and xb > xa:
        lienzo[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    relleno = (lado * lado - (yb - ya) * (xb - xa)) / (lado * lado)
    return lienzo, relleno


def cuadrado_desde_cbis(ruta_dicom):
    """Fallback B1: usa el recorte de CBIS-DDSM, le aplica el pipeline y lo vuelve cuadrado (replicando el borde)."""
    cbis = np.clip(pydicom.dcmread(ruta_dicom).pixel_array.astype(np.float64), 0, 65535).astype(np.uint16)
    img = preprocesar(cbis)
    h, w = img.shape
    lado = max(h, w)
    t, l = (lado - h) // 2, (lado - w) // 2
    cuad = cv2.copyMakeBorder(img, t, lado - h - t, l, lado - w - l, cv2.BORDER_REPLICATE)
    return cuad, lado, 100 * (1 - h * w / (lado * lado))


def ventana_desde_cbis(ruta_dicom, tam, escala):
    """Fallback B1 con escala fija: el recorte de CBIS-DDSM (con el pipeline) se reduce por el MISMO factor que el resto
    y se centra en un lienzo tam x tam (replicando el borde)."""
    cbis = np.clip(pydicom.dcmread(ruta_dicom).pixel_array.astype(np.float64), 0, 65535).astype(np.uint16)
    img = cv2.resize(preprocesar(cbis), None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    h, w = img.shape
    if h > tam or w > tam:                                    # recorte central si no cabe
        y0, x0 = max((h - tam) // 2, 0), max((w - tam) // 2, 0)
        img = img[y0:y0 + tam, x0:x0 + tam]
        h, w = img.shape
    t, l = (tam - h) // 2, (tam - w) // 2
    out = cv2.copyMakeBorder(img, t, tam - h - t, l, tam - w - l, cv2.BORDER_REPLICATE)
    return out, 100 * (1 - h * w / (tam * tam))


def reescalar(img, tam):
    interp = cv2.INTER_AREA if img.shape[0] > tam else cv2.INTER_CUBIC
    out = cv2.resize(img, (tam, tam), interpolation=interp)
    return np.clip(out, 0, 65535).astype(np.uint16)


def figura(filas, salida_png, procesadas, tam):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(filas)
    fig, ax = plt.subplots(n, 2, figsize=(7, 3.2 * n), squeeze=False)
    for k, f in enumerate(filas):
        full = cv2.imread(str(Path(procesadas) / f'{f["serie_uid_full"]}.png'), cv2.IMREAD_UNCHANGED)
        rec = cv2.imread(f['ruta_salida'], cv2.IMREAD_UNCHANGED)
        ax[k, 0].imshow(full, cmap='gray')
        lado = f['lado_px']
        if not pd.isna(f['cx']):
          ax[k, 0].add_patch(plt.Rectangle((f['cx'] - lado / 2, f['cy'] - lado / 2), lado, lado,
                                         fill=False, edgecolor='red', linewidth=1.5))
        ax[k, 0].set_title(f'{f["lesion_id"]}', fontsize=7)
        ax[k, 1].imshow(rec, cmap='gray')
        ax[k, 1].set_title(f'{f["tipo_lesion"]} - {f["label"]} - {tam}x{tam}', fontsize=7)
        for a in ax[k]:
            a.axis('off')
    plt.tight_layout()
    plt.savefig(salida_png, dpi=110)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lesiones', default='birads3_lesiones.csv')
    ap.add_argument('--inventario', default='recortes_inventario.csv')
    ap.add_argument('--procesadas', default='data/procesadas_v2')
    ap.add_argument('--salida', default='data/recortes_380')
    ap.add_argument('--tam', type=int, default=380)
    ap.add_argument('--margen', type=float, default=0.25, help='margen por lado, fraccion del lado mayor')
    ap.add_argument('--limite', type=int, default=None)
    ap.add_argument('--correcciones', default=None, help='CSV de localizar_por_plantilla.py (lesion_id, cy, cx, corregir)')
    ap.add_argument('--fallback-cbis', default=None, help='txt con lesion_id (uno por linea) para usar el recorte de CBIS-DDSM')
    ap.add_argument('--escala-fija', type=float, default=None,
                    help='MISMO factor de escala para todas las lesiones (p. ej. 0.5): ventana = tam/escala px. Elimina la '
                         'huella de nitidez que delata el tamano de la lesion. Usa --salida distinta (p. ej. data/recortes_fijo)')
    ap.add_argument('--log', default='recortes_log.csv', help='archivo del registro (usa otro nombre para no sobrescribir el anterior)')
    ap.add_argument('--sin-ajuste-borde', action='store_true',
                    help='no desplazar la caja cuando se sale de la imagen (rellena con ceros)')
    ap.add_argument('--figura', default='docs/figura_recortes.png')
    a = ap.parse_args()

    df = pd.read_csv(a.lesiones).merge(pd.read_csv(a.inventario), on='lesion_id')
    df = df[df['estado'] == 'ok']
    if a.limite:
        df = df.sample(min(a.limite, len(df)), random_state=0)
    Path(a.salida).mkdir(parents=True, exist_ok=True)
    if a.fallback_cbis and not Path(a.fallback_cbis).exists():
        sys.exit(f'No existe {a.fallback_cbis}. Ejecuta antes la version NUEVA de localizar_por_plantilla.py (la que crea fallback_cbis.txt).')
    fallback = set(Path(a.fallback_cbis).read_text().split()) if a.fallback_cbis else set()
    if fallback:
        print(f'Lesiones con recorte directo de CBIS-DDSM: {len(fallback)}')
    corr = {}
    if a.correcciones:
        c = pd.read_csv(a.correcciones)
        c = c[c['corregir'] == True]
        corr = {x['lesion_id']: (x['cy'], x['cx']) for x in c.to_dict('records')}
        print(f'Correcciones de centro aplicables: {len(corr)}')

    filas = []
    for i, r in enumerate(df.to_dict('records'), 1):
        f = {'lesion_id': r['lesion_id'], 'serie_uid_full': r['serie_uid_full'], 'tipo_lesion': r['tipo_lesion'],
             'label': r['label'], 'ok': False, 'error': ''}
        try:
            destino = Path(a.salida) / f'{r["lesion_id"]}.png'
            if r['lesion_id'] in fallback:
                if a.escala_fija:
                    out, relleno_pct = ventana_desde_cbis(r['ruta_recorte'], a.tam, a.escala_fija)
                    cbis_h, cbis_w = pydicom.dcmread(r['ruta_recorte']).pixel_array.shape
                    lado = max(cbis_h, cbis_w)
                    factor = a.escala_fija
                else:
                    cuad, lado, relleno_pct = cuadrado_desde_cbis(r['ruta_recorte'])
                    out = reescalar(cuad, a.tam)
                    factor = a.tam / lado
                cv2.imwrite(str(destino), out)
                f.update(ok=True, ruta_salida=str(destino), cy=np.nan, cx=np.nan, lado_px=lado,
                         factor_escala=round(factor, 3), pct_relleno=round(relleno_pct, 1),
                         mascara_reescalada=False, centro_corregido=False, fuente='cbis_crop')
                filas.append(f)
                continue
            full = cv2.imread(str(Path(a.procesadas) / f'{r["serie_uid_full"]}.png'), cv2.IMREAD_UNCHANGED)
            if full is None:
                raise FileNotFoundError('falta la imagen preprocesada (corre preprocesamiento_v2.py)')
            if full.shape != (r['full_alto'], r['full_ancho']):
                raise ValueError(f'tamano procesada {full.shape} != DICOM {(r["full_alto"], r["full_ancho"])}')
            ry, rx = r['full_alto'] / r['mask_alto'], r['full_ancho'] / r['mask_ancho']
            y0, y1 = r['bbox_y0'] * ry, (r['bbox_y1'] + 1) * ry - 1
            x0, x1 = r['bbox_x0'] * rx, (r['bbox_x1'] + 1) * rx - 1
            cy, cx, lado = caja_cuadrada(y0, y1, x0, x1, a.margen)
            lado_bbox = lado                                   # lado "natural" (caja + margen): sigue siendo el TAMANO de la lesion
            lado_caja = int(max(y1 - y0 + 1, x1 - x0 + 1))     # lado de la caja sin margen
            if a.escala_fija:
                lado = int(round(a.tam / a.escala_fija))       # ventana fija igual para todas
            corregida = r['lesion_id'] in corr
            if corregida:
                cy, cx = corr[r['lesion_id']]
            if not a.sin_ajuste_borde:
                h, w = full.shape
                if lado <= h:
                    cy = min(max(cy, lado / 2), h - lado / 2)
                if lado <= w:
                    cx = min(max(cx, lado / 2), w - lado / 2)
            cuad, relleno = extraer_cuadrado(full, cy, cx, lado)
            out = reescalar(cuad, a.tam)
            cv2.imwrite(str(destino), out)
            f.update(ok=True, ruta_salida=str(destino), cy=round(cy, 1), cx=round(cx, 1), lado_px=lado_bbox,
                     ventana_px=lado, caja_excede_ventana=bool(a.escala_fija and lado_caja > lado),
                     factor_escala=round(a.tam / lado, 3), pct_relleno=round(100 * relleno, 1),
                     mascara_reescalada=bool(abs(ry - 1) > 0.001 or abs(rx - 1) > 0.001),
                     centro_corregido=corregida, fuente='plantilla' if corregida else 'mascara')
        except Exception as e:
            f['error'] = str(e)[:120]
        filas.append(f)
        if i % 100 == 0 or i == len(df):
            print(f'  {i}/{len(df)}')

    log = pd.DataFrame(filas)
    log.to_csv(a.log, index=False)
    ok = log[log.ok]
    print(f'\nRecortes generados: {len(ok)} de {len(log)} | errores: {len(log) - len(ok)}')
    if len(ok):
        print(f'Mascaras reescaladas: {int(ok.mascara_reescalada.sum())} | centros corregidos: {int(ok.centro_corregido.sum())}')
        print('Fuente del recorte:', ok.fuente.value_counts().to_dict())
        if a.escala_fija:
            n = int(ok.get('caja_excede_ventana', pd.Series(dtype=bool)).fillna(False).sum())
            print(f'ESCALA FIJA {a.escala_fija}: ventana de {int(round(a.tam / a.escala_fija))} px | '
                  f'lesiones cuya caja es mayor que la ventana (quedan recortadas): {n} de {len(ok)}')
        print(f'Lado del recorte (px) mediana {int(ok.lado_px.median())}, max {int(ok.lado_px.max())}')
        print(f'Factor de escala a {a.tam}px: mediana {ok.factor_escala.median():.2f} '
              f'(<1 reduce, >1 amplia)')
        print(f'Recortes con >10 % de relleno (lesion cerca del borde): {int((ok.pct_relleno > 10).sum())}')
        if len(log) > len(ok):
            print('Primeros errores:', log[~log.ok]['error'].value_counts().head(3).to_dict())
        # Figura: hasta 3 lesiones por combinacion tipo x clase
        muestra = []
        for _, g in ok.groupby(['tipo_lesion', 'label']):
            muestra += g.sample(min(3, len(g)), random_state=0).to_dict('records')
        Path(a.figura).parent.mkdir(parents=True, exist_ok=True)
        figura(muestra, a.figura, a.procesadas, a.tam)
        print(f'Figura de validacion: {a.figura}')
    print(f'Log: {a.log}')


if __name__ == '__main__':
    main()