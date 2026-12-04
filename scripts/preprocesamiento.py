import os
import pydicom
import numpy as np
import cv2
from pathlib import Path

# ── Rutas ──────────────────────────────────────────────────────────────
RAW_DIR    = Path('data/raw')
OUTPUT_DIR = Path('data/procesadas')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def cargar_dicom(ruta):
    """Carga imagen DICOM y devuelve array de 16 bits."""
    ds = pydicom.dcmread(str(ruta))
    imagen = ds.pixel_array.astype(np.uint16)
    return imagen

def normalizar_16_a_8(imagen):
    """Normaliza de 16 bits a 8 bits por percentil 1-99."""
    p1  = np.percentile(imagen, 1)
    p99 = np.percentile(imagen, 99)
    imagen_norm = np.clip(imagen, p1, p99)
    imagen_norm = ((imagen_norm - p1) / (p99 - p1) * 255).astype(np.uint8)
    return imagen_norm

def aplicar_clahe(imagen):
    """Aplica CLAHE con tileGridSize 8x8 y clipLimit 2.0."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(imagen)

def aplicar_gaussiano(imagen):
    """Aplica filtro Gaussiano kernel 5x5, sigma 1.0."""
    return cv2.GaussianBlur(imagen, (5, 5), 1.0)

def procesar_imagen(ruta_dicom, nombre_salida):
    """Pipeline completo para una imagen."""
    imagen = cargar_dicom(ruta_dicom)
    imagen = normalizar_16_a_8(imagen)
    imagen = aplicar_clahe(imagen)
    imagen = aplicar_gaussiano(imagen)
    ruta_salida = OUTPUT_DIR / nombre_salida
    cv2.imwrite(str(ruta_salida), imagen)
    return ruta_salida

# ── Ejecutar sobre todas las imágenes DICOM ────────────────────────────
archivos = list(RAW_DIR.rglob('*.dcm'))
print(f'Imágenes encontradas: {len(archivos)}')

for i, ruta in enumerate(archivos[:5]):  # primero probamos con 5
    nombre = f'imagen_{i:04d}.png'
    salida = procesar_imagen(ruta, nombre)
    print(f'[{i+1}/5] Guardada: {salida}')

print('Prueba completada.')