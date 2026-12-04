"""
verificar_entorno.py  --  Semana 9 (decidir DONDE entrenar: Mac local o GPU en la nube)

Revisa Python, TensorFlow y PyTorch, los dispositivos de computo disponibles y mide cuanto tarda
EfficientNet-B4 (entrada 380x380, pesos aleatorios, sin descargar nada) en entrenar un lote.
Con eso estima el tiempo por epoca y el tiempo total para tus datos.

Uso:  python3 verificar_entorno.py
Puedes correrlo en cada entorno que quieras comparar (venv actual, venv nuevo con Python 3.12, Colab...).
"""
import platform
import sys
import time

BATCH = 8
PASOS_CALENTAMIENTO = 2
PASOS_MEDIDOS = 4
N_ENTRENAMIENTO_POR_FOLD = 305      # ~80 % de las 381 lesiones de dev
EPOCAS = 30
FOLDS = 5


def estimar(nombre, seg_por_lote):
    img_s = BATCH / seg_por_lote
    ep = N_ENTRENAMIENTO_POR_FOLD / img_s / 60
    print(f'  [{nombre}] {seg_por_lote:.2f} s por lote de {BATCH} ({img_s:.1f} imagenes/s)')
    print(f'  Estimado: {ep:.1f} min por epoca | {ep * EPOCAS:.0f} min por fold de {EPOCAS} epocas | '
          f'{ep * EPOCAS * FOLDS / 60:.1f} h para {FOLDS} folds')


def probar_tensorflow():
    try:
        import tensorflow as tf
    except Exception as e:
        print(f'TensorFlow: NO disponible ({type(e).__name__}: {str(e)[:100]})')
        return False
    print(f'TensorFlow {tf.__version__} | Keras {tf.keras.__version__}')
    dispositivos = tf.config.list_physical_devices()
    print('  Dispositivos:', [d.name for d in dispositivos])
    try:
        import numpy as np
        modelo = tf.keras.applications.EfficientNetB4(weights=None, input_shape=(380, 380, 3),
                                                      classes=1, classifier_activation='sigmoid')
        modelo.compile(optimizer='adam', loss='binary_crossentropy')
        x = np.random.uniform(0, 255, (BATCH, 380, 380, 3)).astype('float32')
        y = np.zeros((BATCH, 1), dtype='float32')
        for _ in range(PASOS_CALENTAMIENTO):
            modelo.train_on_batch(x, y)
        t = time.time()
        for _ in range(PASOS_MEDIDOS):
            modelo.train_on_batch(x, y)
        estimar('TensorFlow', (time.time() - t) / PASOS_MEDIDOS)
    except Exception as e:
        print(f'  La prueba de entrenamiento FALLO: {type(e).__name__}: {str(e)[:150]}')
    return True


def probar_torch():
    try:
        import torch
        import torchvision
    except Exception as e:
        print(f'PyTorch: NO disponible ({type(e).__name__})')
        return False
    disp = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'PyTorch {torch.__version__} | dispositivo: {disp}')
    try:
        m = torchvision.models.efficientnet_b4(weights=None, num_classes=1).to(disp)
        opt = torch.optim.Adam(m.parameters())
        x = torch.rand(BATCH, 3, 380, 380, device=disp)
        y = torch.zeros(BATCH, 1, device=disp)
        def paso():
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(m(x), y).backward()
            opt.step()
            if disp == 'mps':
                torch.mps.synchronize()
            elif disp == 'cuda':
                torch.cuda.synchronize()
        for _ in range(PASOS_CALENTAMIENTO):
            paso()
        t = time.time()
        for _ in range(PASOS_MEDIDOS):
            paso()
        estimar(f'PyTorch/{disp}', (time.time() - t) / PASOS_MEDIDOS)
    except Exception as e:
        print(f'  La prueba de entrenamiento FALLO: {type(e).__name__}: {str(e)[:150]}')
    return True


def main():
    print(f'Python {sys.version.split()[0]} | {platform.system()} {platform.machine()} | {platform.platform()}\n')
    tf_ok = probar_tensorflow()
    print()
    torch_ok = probar_torch()
    print()
    if not (tf_ok or torch_ok):
        print('Ni TensorFlow ni PyTorch estan instalados en este entorno.')
        print('Opciones: instalar TensorFlow en un entorno con Python 3.12, o usar Colab/Kaggle (ya lo traen).')
    print('Pasa esta salida completa para decidir donde entrenar.')


if __name__ == '__main__':
    main()