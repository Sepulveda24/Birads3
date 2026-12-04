"""
baselines_sesgo.py  --  Semana 8/9 (auditoria de atajos: ¿que tanto predice la clase SIN mirar la lesion?)

Para cada grupo de caracteristicas "no clinicas" se entrena una regresion logistica sencilla y se mide
el AUC-ROC en validacion cruzada (folds de split_lesiones.csv, SOLO sobre 'dev'; el test no se toca).
Si algun grupo da AUC claramente > 0.5, la red podria aprender ese atajo en vez de la lesion, y su
resultado tendra que superar ese baseline para ser creible.

Uso (desde birads3_project):  python3 baselines_sesgo.py
Salida: baselines_sesgo.csv
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEMILLA = 42


def main():
    split = pd.read_csv('split_lesiones.csv')[['lesion_id', 'conjunto', 'fold']]
    les = pd.read_csv('birads3_lesiones.csv')[['lesion_id', 'tipo_lesion', 'label']]
    inv = pd.read_csv('recortes_inventario.csv')[['lesion_id', 'full_alto', 'full_ancho']]
    log = pd.read_csv('recortes_log.csv')[['lesion_id', 'lado_px']]
    cal = pd.read_csv('calidad_recortes.csv')[['lesion_id', 'pct_relleno', 'pct_saturado']]
    df = split.merge(les, on='lesion_id').merge(inv, on='lesion_id').merge(log, on='lesion_id').merge(cal, on='lesion_id')
    dev = df[df.conjunto == 'dev'].reset_index(drop=True)
    y = (dev.label == 'MALIGNO').astype(int).values
    dev['es_calcificacion'] = (dev.tipo_lesion == 'CALCIFICACION').astype(int)
    dev['area_imagen_mpx'] = dev.full_alto * dev.full_ancho / 1e6
    dev['log_lado_lesion'] = np.log(dev.lado_px)

    grupos = {
        'solo tipo de lesion': ['es_calcificacion'],
        'dimensiones de la mamografia': ['full_alto', 'full_ancho', 'area_imagen_mpx'],
        'tamano de la lesion (px)': ['log_lado_lesion'],
        'artefactos del recorte (relleno, saturacion)': ['pct_relleno', 'pct_saturado'],
    }
    grupos['todas juntas'] = sorted({c for g in grupos.values() for c in g})

    rng = np.random.default_rng(SEMILLA)
    filas = []
    for nombre, cols in grupos.items():
        oof = np.zeros(len(dev))
        for k in sorted(dev.fold.unique()):
            tr, te = (dev.fold != k).values, (dev.fold == k).values
            m = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000))
            m.fit(dev.loc[tr, cols], y[tr])
            oof[te] = m.predict_proba(dev.loc[te, cols])[:, 1]
        auc = roc_auc_score(y, oof)
        boots = []
        for _ in range(1000):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max():
                boots.append(roc_auc_score(y[i], oof[i]))
        lo, hi = np.percentile(boots, (2.5, 97.5))
        filas.append({'caracteristicas': nombre, 'auc': round(auc, 3), 'ic95_bajo': round(lo, 3), 'ic95_alto': round(hi, 3)})

    out = pd.DataFrame(filas)
    print(f'Lesiones dev: {len(dev)} | malignas: {int(y.sum())}\n')
    print(out.to_string(index=False))
    out.to_csv('baselines_sesgo.csv', index=False)
    print('\nGuardado: baselines_sesgo.csv  (AUC fuera de fold; 0.5 = azar)')


if __name__ == '__main__':
    main()