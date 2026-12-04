"""Pruebas del pipeline. Ejecuta desde birads3_project:  python3 -m pytest tests -v"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from preprocesamiento_v2 import (Parametros, normalizar_percentiles, aplicar_clahe,
                                 aplicar_gauss, preprocesar)


def imagen_prueba(alto=256, ancho=256, semilla=0):
    rng = np.random.default_rng(semilla)
    return rng.integers(500, 40000, size=(alto, ancho)).astype(np.uint16)


def test_conserva_forma_y_16_bits():
    out = preprocesar(imagen_prueba())
    assert out.shape == (256, 256)
    assert out.dtype == np.uint16


def test_normalizacion_usa_todo_el_rango():
    out = normalizar_percentiles(imagen_prueba())
    assert out.min() == 0 and out.max() == 65535


def test_es_determinista():
    img = imagen_prueba()
    assert np.array_equal(preprocesar(img), preprocesar(img))   # RNF-06


def test_imagen_constante_no_falla():
    out = preprocesar(np.full((64, 64), 1234, dtype=np.uint16))
    assert out.shape == (64, 64) and out.max() == 0


def test_gauss_reduce_el_ruido():
    img = normalizar_percentiles(imagen_prueba())
    assert aplicar_gauss(img).astype(float).std() < img.astype(float).std()


def test_parametros_del_srs():
    p = Parametros()
    assert (p.percentil_bajo, p.percentil_alto) == (1.0, 99.0)
    assert p.clahe_clip == 2.0 and p.clahe_tile == (8, 8)
    assert p.gauss_kernel == (5, 5) and p.gauss_sigma == 1.0


def test_clahe_conserva_16_bits():
    out = aplicar_clahe(normalizar_percentiles(imagen_prueba()))
    assert out.dtype == np.uint16
