"""
preparar_preentrenamiento.py  ·  Semana 11 · Mié 28 oct
Selecciona las lesiones de CBIS-DDSM para el preentrenamiento benigno/maligno
SIN fuga hacia el trabajo de BI-RADS 3.

Regla anti-fuga: se excluye a TODA participante que tenga al menos una lesión
BI-RADS 3 (desarrollo y prueba), no solo a las de prueba. Se agrupa por
participante (P_#####), no por patient_id, porque una participante tiene varios.

Uso (desde la carpeta del proyecto, donde están los 4 CSV de CBIS-DDSM):
    python preparar_preentrenamiento.py
    python preparar_preentrenamiento.py --dir-completas data/raw --dir-recortes data/raw_recortes
    python preparar_preentrenamiento.py --excluir split_lesiones.csv      # verificación extra

Salidas:
    preentrenamiento_lesiones.csv            (una fila por lesión, con etiqueta y val)
    series_completas_preentrenamiento.txt    (Series UID de mamografías completas)
    series_recortes_preentrenamiento.txt     (Series UID de recortes + máscaras)
    resumen_preentrenamiento.txt             (N, M, desbalance y GB estimados)
Los .txt se pasan a crear_manifest_v2.py para generar el .tcia de descarga.
"""
import argparse, hashlib, re
from pathlib import Path
import pandas as pd

ARCHIVOS = [("mass_case_description_train_set.csv", "masa", "train"),
            ("mass_case_description_test_set.csv", "masa", "test"),
            ("calc_case_description_train_set.csv", "calcificacion", "train"),
            ("calc_case_description_test_set.csv", "calcificacion", "test")]
OBLIG = ["patient_id", "assessment", "pathology", "image_file_path",
         "cropped_image_file_path", "roi_mask_file_path"]
PAT = re.compile(r"P_\d{5}")


def cargar(carpeta: Path) -> pd.DataFrame:
    partes = []
    for nombre, tipo, part in ARCHIVOS:
        df = pd.read_csv(carpeta / nombre)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df["tipo"], df["particion_cbis"] = tipo, part
        partes.append(df)
    df = pd.concat(partes, ignore_index=True)
    faltan = [c for c in OBLIG if c not in df.columns]
    if faltan:
        raise SystemExit(f"Faltan columnas {faltan}. Columnas halladas: {list(df.columns)}")
    df["participante"] = df.patient_id.astype(str).str.extract(f"({PAT.pattern})")[0]
    df["assessment"] = pd.to_numeric(df.assessment, errors="coerce")
    df["patologia"] = df.pathology.astype(str).str.upper().str.strip()
    df["etiqueta"] = (df.patologia == "MALIGNANT").astype(int)   # BENIGN y BENIGN_WITHOUT_CALLBACK = 0
    return df


def serie(ruta):
    p = str(ruta).strip().split("/")
    return p[-2] if len(p) >= 3 else None


def val_por_participante(p, semilla):
    return int(int(hashlib.md5(f"{semilla}{p}".encode()).hexdigest(), 16) % 10 == 0)


def mb_medio(carpeta):
    # solo archivos reales: hay carpetas cuyo nombre termina en .dcm
    t = [f.stat().st_size for f in Path(carpeta).rglob("*.dcm") if f.is_file()]
    return (sum(t) / len(t) / 1e6, len(t)) if t else (None, 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--carpeta", type=Path, default=Path("."))
    ap.add_argument("--excluir", type=Path, help="CSV extra con participantes a excluir (busca P_#####)")
    ap.add_argument("--dir-completas", type=Path)
    ap.add_argument("--dir-recortes", type=Path)
    ap.add_argument("--semilla", default="preentrenamiento-v1")
    a = ap.parse_args()

    df = cargar(a.carpeta)
    b3 = df[df.assessment == 3]
    excl = set(b3.participante.dropna())
    L = [f"Control BI-RADS 3 según los CSV: {len(b3)} lesiones "
         f"({(b3.tipo=='masa').sum()} masas, {(b3.tipo=='calcificacion').sum()} calcificaciones; "
         f"esperado 364 y 113), {len(excl)} participantes (esperado 246)"]
    if a.excluir:
        extra = set(PAT.findall(a.excluir.read_text(encoding="utf-8", errors="ignore")))
        L.append(f"--excluir: {len(extra)} participantes; fuera de la regla BI-RADS 3: {len(extra - excl)}")
        excl |= extra

    pre = df[~df.participante.isin(excl)].copy()
    assert not (set(pre.participante) & excl), "FUGA: participante excluida en el conjunto"
    pre["val"] = pre.participante.map(lambda p: val_por_participante(p, a.semilla))
    pre["serie_completa"] = pre.image_file_path.map(serie)
    pre["serie_recorte"] = pre.cropped_image_file_path.map(serie)
    pre["serie_mascara"] = pre.roi_mask_file_path.map(serie)
    cols = ["participante", "patient_id", "tipo", "particion_cbis", "left_or_right_breast", "image_view",
            "assessment", "pathology", "etiqueta", "val", "image_file_path", "cropped_image_file_path",
            "roi_mask_file_path", "serie_completa", "serie_recorte", "serie_mascara"]
    pre = pre.reindex(columns=cols)
    pre.to_csv(a.carpeta / "preentrenamiento_lesiones.csv", index=False)

    comp = sorted(set(pre.serie_completa.dropna()))
    rec = sorted(set(pre.serie_recorte.dropna()) | set(pre.serie_mascara.dropna()))
    (a.carpeta / "series_completas_preentrenamiento.txt").write_text("\n".join(comp) + "\n")
    (a.carpeta / "series_recortes_preentrenamiento.txt").write_text("\n".join(rec) + "\n")

    n, m = len(pre), pre.participante.nunique()
    L += [f"\nCONJUNTO DE PREENTRENAMIENTO: {n} lesiones de {m} participantes",
          f"  Malignas: {pre.etiqueta.sum()} ({100*pre.etiqueta.mean():.1f} %)  ·  Benignas: {(1-pre.etiqueta).sum()}",
          f"  Por tipo: {pre.tipo.value_counts().to_dict()}",
          f"  Por BI-RADS: {pre.assessment.value_counts().sort_index().to_dict()}",
          f"  Patología original: {pre.patologia.value_counts().to_dict() if 'patologia' in pre else pre.pathology.value_counts().to_dict()}",
          f"  Validación interna (10 % de participantes): {int(pre.val.sum())} lesiones de {pre[pre.val==1].participante.nunique()} participantes",
          f"  Series a descargar: {len(comp)} completas · {len(rec)} recortes+máscaras"]
    for nombre, carpeta, k in [("completas", a.dir_completas, len(comp)), ("recortes", a.dir_recortes, len(rec))]:
        if carpeta:
            mb, nf = mb_medio(carpeta)
            L.append(f"  Peso estimado {nombre}: {k*mb/1000:.1f} GB (media {mb:.1f} MB × {k}; medido en {nf} archivos de {carpeta})"
                     if mb else f"  {nombre}: no se hallaron .dcm en {carpeta}")
    txt = "\n".join(L)
    (a.carpeta / "resumen_preentrenamiento.txt").write_text(txt, encoding="utf-8")
    print(txt)
