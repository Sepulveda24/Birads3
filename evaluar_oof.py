"""
evaluar_oof.py  --  Semana 9/10 (metricas finales fuera de fold, con IC por participante)

Lee resultados/<nombre>/oof_predicciones.csv y calcula: AUC-ROC global, por tipo de lesion y por fold;
sensibilidad, especificidad, VPP, VPN y F1 con umbral 0.5 y con el umbral que logra sensibilidad >= 85 %
(elegido en estas mismas predicciones fuera de fold: es OPTIMISTA; el umbral definitivo se aplica una sola
vez al test en el corte 80 %); y VPP/VPN ajustados a prevalencia clinica de 2 %.
Genera metricas_<nombre>.csv y docs/curvas_<nombre>.png (ROC, matriz de confusion, curvas de entrenamiento).

Uso:  python3 evaluar_oof.py --nombre exp_base
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from metricas import (metricas_umbral, vpp_vpn_ajustados, umbral_para_sensibilidad,
                      auc_con_ic, ic_bootstrap_por_grupo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nombre', default='exp_base')
    ap.add_argument('--salida', default='resultados')
    ap.add_argument('--split', default='split_lesiones.csv')
    ap.add_argument('--objetivo-sens', type=float, default=0.85)
    ap.add_argument('--bootstrap', type=int, default=1000)
    a, _ = ap.parse_known_args()

    ruta = Path(a.salida) / a.nombre
    o = pd.read_csv(ruta / 'oof_predicciones.csv')
    s = pd.read_csv(a.split)[['lesion_id', 'participante', 'tipo_lesion']]
    d = o.merge(s, on='lesion_id')
    y, p, g = d.y.values, d.prob.values, d.participante.values
    print(f'Experimento {a.nombre}: {len(d)} lesiones, {int(y.sum())} malignas, {d.participante.nunique()} participantes\n')

    filas = []
    auc, (lo, hi) = auc_con_ic(y, p, g, a.bootstrap)
    filas.append({'metrica': 'AUC-ROC global', 'valor': auc, 'ic95_bajo': lo, 'ic95_alto': hi})
    for tipo, x in d.groupby('tipo_lesion'):
        if x.y.nunique() == 2:
            v, (l, h) = auc_con_ic(x.y.values, x.prob.values, x.participante.values, a.bootstrap)
            filas.append({'metrica': f'AUC-ROC {tipo}', 'valor': v, 'ic95_bajo': l, 'ic95_alto': h})
    for k, x in d.groupby('fold'):
        filas.append({'metrica': f'AUC-ROC fold {k}', 'valor': roc_auc_score(x.y, x.prob), 'ic95_bajo': np.nan, 'ic95_alto': np.nan})

    u85 = umbral_para_sensibilidad(y, p, a.objetivo_sens)
    for nombre, u in (('umbral 0.5', 0.5), (f'umbral para sensibilidad >= {a.objetivo_sens:.0%} (optimista)', u85)):
        r = metricas_umbral(y, p, u)
        filas.append({'metrica': f'[{nombre}] umbral', 'valor': u, 'ic95_bajo': np.nan, 'ic95_alto': np.nan})
        for clave in ('sensibilidad', 'especificidad', 'vpp', 'vpn', 'f1'):
            lo, hi = ic_bootstrap_por_grupo(y, p, g, lambda yy, pp, c=clave, uu=u: metricas_umbral(yy, pp, uu)[c], a.bootstrap)
            filas.append({'metrica': f'[{nombre}] {clave}', 'valor': r[clave], 'ic95_bajo': lo, 'ic95_alto': hi})
        vpp2, vpn2 = vpp_vpn_ajustados(r['sensibilidad'], r['especificidad'], 0.02)
        filas.append({'metrica': f'[{nombre}] VPP ajustado a prevalencia 2 %', 'valor': vpp2, 'ic95_bajo': np.nan, 'ic95_alto': np.nan})
        filas.append({'metrica': f'[{nombre}] VPN ajustado a prevalencia 2 %', 'valor': vpn2, 'ic95_bajo': np.nan, 'ic95_alto': np.nan})

    t = pd.DataFrame(filas)
    t.to_csv(f'metricas_{a.nombre}.csv', index=False)
    with pd.option_context('display.float_format', '{:.3f}'.format, 'display.width', 200):
        print(t.to_string(index=False))

    # ---- figura ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    Path('docs').mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, label=f'AUC {auc:.3f}')
    ax[0].plot([0, 1], [0, 1], '--', color='gray')
    ax[0].set(xlabel='1 - especificidad', ylabel='sensibilidad', title='ROC fuera de fold')
    ax[0].legend()
    r = metricas_umbral(y, p, u85)
    cm = np.array([[r['tn'], r['fp']], [r['fn'], r['tp']]])
    ax[1].imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            ax[1].text(j, i, cm[i, j], ha='center', va='center', fontsize=14)
    ax[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=['benigno', 'maligno'], yticklabels=['benigno', 'maligno'],
              xlabel='prediccion', ylabel='real', title=f'Matriz de confusion (umbral {u85:.2f})')
    ruta_log = ruta / 'log_entrenamiento.csv'
    if ruta_log.exists():
        lg = pd.read_csv(ruta_log)
        m = lg.groupby('epoca')[['loss', 'val_loss']].mean()
        ax[2].plot(m.index, m['loss'], label='entrenamiento')
        ax[2].plot(m.index, m['val_loss'], label='validacion')
        ax[2].set(xlabel='epoca', ylabel='perdida (media de folds)', title='Curvas de entrenamiento')
        ax[2].legend()
    else:
        ax[2].hist(p[y == 0], bins=20, alpha=.6, label='benignas')
        ax[2].hist(p[y == 1], bins=20, alpha=.6, label='malignas')
        ax[2].set(xlabel='probabilidad predicha', ylabel='lesiones', title='Distribucion de probabilidades')
        ax[2].legend()
    plt.tight_layout()
    plt.savefig(f'docs/curvas_{a.nombre}.png', dpi=110)
    print(f'\nGuardados: metricas_{a.nombre}.csv, docs/curvas_{a.nombre}.png')


if __name__ == '__main__':
    main()