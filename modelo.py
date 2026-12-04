"""
modelo.py  --  Semana 9, miercoles 7 oct (EfficientNet-B4 con Transfer Learning)

Estrategia en dos etapas (estandar en Transfer Learning con pocos datos):
  Etapa 1: base congelada (pesos de ImageNet) -> solo se entrena la cabeza (Dense sigmoide).  lr = 1e-3
  Etapa 2: se descongelan las ultimas N capas de la base (las capas BatchNormalization siguen
           congeladas) y se ajusta con un lr pequeno.                                          lr = 1e-5
Se debe RECOMPILAR despues de cambiar que capas son entrenables (lo hace compilar()).

Uso:
    from modelo import semillas, construir_modelo, compilar, descongelar
    semillas(42)
    modelo, base = construir_modelo()           # pesos='imagenet' descarga los pesos la primera vez
    compilar(modelo, lr=1e-3)
    ... fit (etapa 1) ...
    descongelar(modelo, base, ultimas=40); compilar(modelo, lr=1e-5)
    ... fit (etapa 2) ...
"""
import tensorflow as tf

TAM = 380


def semillas(valor=42, determinista=False):
    """Fija las semillas de Python, NumPy y TensorFlow. determinista=True es mas lento pero repetible."""
    tf.keras.utils.set_random_seed(valor)
    if determinista:
        tf.config.experimental.enable_op_determinism()


def construir_modelo(tam=TAM, pesos='imagenet', dropout=0.3):
    """EfficientNet-B4 + GlobalAveragePooling + Dropout + Dense(1, sigmoide). Devuelve (modelo, base) con la base congelada."""
    base = tf.keras.applications.EfficientNetB4(include_top=False, weights=pesos, input_shape=(tam, tam, 3))
    base.trainable = False
    entrada = tf.keras.Input((tam, tam, 3))
    x = base(entrada, training=False)                  # BatchNorm en modo inferencia mientras este congelada
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    salida = tf.keras.layers.Dense(1, activation='sigmoid', name='malignidad')(x)
    return tf.keras.Model(entrada, salida, name='efficientnet_b4_birads3'), base


def descongelar(modelo, base, ultimas=40):
    """Hace entrenables las ultimas `ultimas` capas de la base, excepto BatchNormalization."""
    base.trainable = True
    for capa in base.layers[:-ultimas]:
        capa.trainable = False
    for capa in base.layers:
        if isinstance(capa, tf.keras.layers.BatchNormalization):
            capa.trainable = False
    return modelo


def compilar(modelo, lr=1e-3, jit_compile=False):
    # jit_compile=False: Keras 3 usa XLA por defecto ('auto'); en EfficientNet-B4 tarda ~2 min y gasta mucha RAM
    modelo.compile(
        jit_compile=jit_compile,
        optimizer=tf.keras.optimizers.Adam(lr),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.AUC(curve='PR', name='auc_pr'),
                 tf.keras.metrics.Recall(name='sensibilidad'),
                 tf.keras.metrics.Precision(name='precision')])
    return modelo


def resumen_entrenable(modelo):
    entrenables = sum(int(tf.size(w)) for w in modelo.trainable_weights)
    total = sum(int(tf.size(w)) for w in modelo.weights)
    return entrenables, total