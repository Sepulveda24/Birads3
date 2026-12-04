"""
crear_manifest_v2.py  --  Semana 7, miercoles 23 sep
Crea manifest_v2.tcia SOLO con las series nuevas (series_nuevas.txt).

Ejecuta en la carpeta del proyecto:  python3 crear_manifest_v2.py
"""
from pathlib import Path
import sys

VIEJO = Path('manifest_birads3.tcia')
NUEVAS = Path('series_nuevas.txt')
SALIDA = Path('manifest_v2.tcia')

for f in (VIEJO, NUEVAS):
    if not f.exists():
        sys.exit(f'Falta {f}. Ejecuta antes filtrar_birads3_v2.py en esta carpeta.')

lineas = VIEJO.read_text().splitlines()
# Encabezado = todo lo que NO es un Series UID (los UID empiezan con "1.")
encabezado = [l for l in lineas if l.strip() and not l.strip().startswith('1.')]
uids = [l.strip() for l in NUEVAS.read_text().splitlines() if l.strip()]

SALIDA.write_text('\n'.join(encabezado + uids) + '\n')
print(f'Encabezado copiado de {VIEJO.name}: {len(encabezado)} lineas')
print(f'Series nuevas en {SALIDA.name}: {len(uids)}')