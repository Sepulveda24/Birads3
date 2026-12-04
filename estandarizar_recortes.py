"""
estandarizar_recortes.py  --  quita el BRILLO GLOBAL de cada recorte para comprobar si la ventaja de 'sin_percentil' es un atajo de brillo

Cada recorte se estandariza por si mismo (media 0 y desviacion 1) y se vuelve a mapear de forma lineal y SIN recortar la cola brillante
(z de -5 a +15 -> 0..65535), para no reintroducir la saturacion de calcificaciones que el percentil 99 producia. La media y la desviacion de
cada recorte quedan constantes: ya no se puede usar el brillo absoluto, pero se conserva la forma y el contraste relativo dentro del recorte.
Diseno 2x2 (con el control estandarizado tambien):
  completo_std  vs  sin_percentil_std    -> si la ventaja DESAPARECE, era brillo; si se MANTIENE, viene de no saturar la cola brillante.
Uso (CPU, segundos):
  python3 estandarizar_recortes.py --variante completo
  python3 estandarizar_recortes.py --variante sin_percentil
Despues (GPU, ~17 min cada una):
  python3 entrenar_cv.py --nombre exp_abl_completo_std --dir data/recortes_abl_completo_std
  python3 entrenar_cv.py --nombre exp_abl_sin_percentil_std --dir data/recortes_abl_sin_percentil_std
  python3 auditoria_intensidad.py --variantes completo_std sin_percentil_std      # el brillo ya no debe predecir nada
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def estandarizar(img):
    x = img.astype(np.float64)
    z = (x - x.mean()) / max(x.std(), 1e-6)
    return np.round(np.clip((z + 5.0) / 20.0, 0, 1) * 65535).astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variante', required=True)
    a = ap.parse_args()
    origen, destino = Path(f'data/recortes_abl_{a.variante}'), Path(f'data/recortes_abl_{a.variante}_std')
    destino.mkdir(parents=True, exist_ok=True)
    archivos = sorted(origen.glob('*.png'))
    if not archivos:
        raise SystemExit(f'No hay recortes en {origen}')
    for p in archivos:
        cv2.imwrite(str(destino / p.name), estandarizar(cv2.imread(str(p), cv2.IMREAD_UNCHANGED)))
    print(f'{len(archivos)} recortes estandarizados en {destino}')


if __name__ == '__main__':
    main()
