"""
prototipo_app.py  --  Prototipo (MVP): cargar una mastografia, preprocesarla y estimar el puntaje de riesgo de malignidad (BI-RADS 3)

  pip install streamlit
  streamlit run prototipo_app.py        # desde ~/birads3_project, con (tf) activo; abre http://localhost:8501 en el navegador de Windows

PROTOTIPO DE INVESTIGACION (tesis UAZ). No es un dispositivo medico y no debe usarse para decisiones clinicas.
"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

import prototipo_core as core

st.set_page_config(page_title='Prototipo BI-RADS 3', layout='wide')
st.title('Estimación de malignidad en mastografías BI-RADS 3')
st.warning('**Prototipo de investigación (tesis, UAZ).** No es un dispositivo médico ni una herramienta de diagnóstico. '
           'Es una segunda opinión cuantitativa en estudio, con señal modesta (AUC ≈ 0.7 en desarrollo).')

with st.sidebar:
    st.header('Modelo y archivo')
    exp = st.selectbox('Modelo (promedio de sus 5 folds)', ['exp_preentrenado_fijo', 'exp_escala_fija'])
    ruta = st.text_input('Ruta de un archivo en esta computadora (opcional)', '')
    subido = st.file_uploader('o sube una mastografía (DICOM, PNG, JPG, TIF)', type=['dcm', 'dicom', 'png', 'jpg', 'jpeg', 'tif', 'tiff'])

if subido is not None:
    datos, nombre = subido.getvalue(), subido.name
elif ruta and Path(ruta.strip()).is_file():
    datos, nombre = Path(ruta.strip()).read_bytes(), Path(ruta.strip()).name
else:
    st.info('Sube una mastografía o escribe su ruta en el panel izquierdo. Para una prueba rápida usa una de las imágenes preprocesadas o un '
            'DICOM de `data/raw`.')
    st.stop()


@st.cache_data(show_spinner='Preprocesando (percentil 1–99, CLAHE, filtro Gaussiano)…')
def preparar(datos, nombre):
    img, mm = core.leer_imagen(datos, nombre)
    return img, mm, core.preprocesar(img)


@st.cache_resource(show_spinner='Cargando el modelo…')
def estimador(exp):
    return core.Estimador(exp)


def vista(proc, cajas, maximo=900):
    h, w = proc.shape
    s = min(1.0, maximo / max(h, w))
    rgb = cv2.cvtColor(cv2.resize((proc >> 8).astype(np.uint8), (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
    for y, x, ww, color in cajas:
        cv2.rectangle(rgb, (int(x * s), int(y * s)), (int((x + ww) * s), int((y + ww) * s)), color, 3)
    return rgb


def superponer(rec, cam):
    g = np.repeat((rec >> 8).astype(np.uint8)[..., None], 3, axis=2)
    c = cv2.resize(cam, (core.TAM, core.TAM))
    mapa = cv2.applyColorMap((255 * c / (c.max() + 1e-8)).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (0.6 * g + 0.4 * mapa).astype(np.uint8)


try:
    img, mm, proc = preparar(datos, nombre)
except Exception as e:
    st.error(f'No pude leer el archivo: {e}')
    st.stop()
alto, ancho = proc.shape
c1, c2 = st.columns([3, 2])
with c2:
    st.subheader('Parámetros')
    mm_usado = st.number_input('Tamaño de píxel (mm)', min_value=0.01, max_value=0.5, value=float(mm or 0.0435), format='%.4f')
    if not mm:
        st.caption('El archivo no trae tamaño de píxel: se asume 0.0435 mm (escáner de película de CBIS-DDSM). Corrígelo si lo conoces.')
    w = core.ventana_px(mm_usado, alto, ancho)
    st.caption(f'Ventana de análisis: {w} px (≈ {w * mm_usado:.0f} mm), reducida a 380×380 como en el entrenamiento.')
    modo = st.radio('Ubicación de la lesión', ['Indicar el centro de la lesión', 'Buscar automáticamente (ventana deslizante)'])
    if modo.startswith('Indicar'):
        cx = st.slider('Centro horizontal (px)', 0, ancho - 1, ancho // 2)
        cy = st.slider('Centro vertical (px)', 0, alto - 1, alto // 2)
        yy, xx = core.centro_valido(alto, ancho, cy, cx, w)
        cajas = [(yy - w / 2, xx - w / 2, w, (0, 255, 0))]
    else:
        cajas = []
    ejecutar = st.button('Estimar riesgo', type='primary')

with c1:
    st.subheader('Mastografía preprocesada')
    espacio = st.empty()
    espacio.image(vista(proc, cajas))

if ejecutar:
    try:
        est = estimador(exp)
        if modo.startswith('Indicar'):
            rec, _ = core.recorte(proc, cy, cx, w)
            x = core.a_modelo(rec)
            p, por_fold = est.predecir(x)
            puntaje, folds = float(p[0]), por_fold[:, 0]
        else:
            with st.spinner('Puntuando ventanas…'):
                pos, p, pf = core.buscar(est, proc, w)
            i = int(np.argmax(p))
            puntaje, folds = float(p[i]), pf[:, i]
            y0, x0 = pos[i]
            rec, _ = core.recorte(proc, y0 + w / 2, x0 + w / 2, w)
            x = core.a_modelo(rec)
            top = np.argsort(p)[::-1][:5]
            espacio.image(vista(proc, [(pos[j][0], pos[j][1], w, (0, 255, 0) if j == i else (255, 200, 0)) for j in top]))
            st.caption(f'{len(pos)} ventanas con tejido. Verde: la más sospechosa; amarillo: las siguientes 4.')
        _, cam = est.cam(x)
    except Exception as e:
        st.error(f'No se pudo estimar: {e}')
        st.stop()
    ref = core.referencias('escala_fija_preentrenado' if exp == 'exp_preentrenado_fijo' else 'escala_fija_imagenet')
    st.divider()
    a, b = st.columns(2)
    with a:
        st.metric('Puntaje del modelo (promedio de 5)', f'{puntaje:.2f}')
        st.caption('Puntaje entre 0 y 1 de un modelo con señal modesta. No es una probabilidad calibrada de cáncer.')
        st.write('Puntaje de cada modelo de fold:', ', '.join(f'{v:.2f}' for v in folds))
        if ref:
            lado = 'por encima' if puntaje >= ref['umbral'] else 'por debajo'
            st.write(f'Está **{lado}** del umbral de referencia ({ref["umbral"]:.2f}).')
            st.info(f'Ese umbral se fijó en desarrollo (CBIS-DDSM) para una sensibilidad de {100 * ref["sens"]:.0f} %; con él la especificidad fue '
                    f'{100 * ref["esp"]:.0f} %. Con una prevalencia de 2 % en BI-RADS 3, su valor predictivo positivo sería de unos '
                    f'{100 * ref["vpp2"]:.0f} %: la mayoría de los puntajes altos serían falsos positivos. El promedio de 5 modelos tiene '
                    'menos dispersión que uno solo, así que el umbral es solo orientativo.')
        else:
            st.caption('Aún no hay `congelado.json`: no se muestra el umbral de referencia.')
    with b:
        st.image(superponer(rec, cam), caption='Zona que más influye en el puntaje (Grad-CAM del primer modelo de fold)', width=380)
