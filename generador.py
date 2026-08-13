"""
generador.py
------------
Script principal de recuperacion (Etapa 1, CODEFEST AD ASTRA 2026).
Lee las 50 consultas (q001-q050), consulta el indice FAISS y genera
resultados.jsonl con el esquema exigido en la Seccion 9 del reto.

Contrato de invocacion (Seccion 1.5 del reto): se invoca sin argumentos,
parado en la raiz del directorio de entrega:

    python generador.py

o explicitando los tres argumentos opcionales (equivalente a lo anterior):

    python generador.py --consultas consultas.jsonl \
                         --base-vectorial ./base_vectorial \
                         --salida resultados.jsonl

Todas las rutas son relativas al directorio desde el que se ejecuta el
script (la raiz de entrega/). Requiere que la base vectorial ya exista
(ver build_index.py):
    base_vectorial/encoder_e5small/index.faiss
    base_vectorial/encoder_e5small/metadata.jsonl
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from collections import defaultdict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import kb_common as kb

TOP_K_CANDIDATOS = 50   # candidatos internos para poder agregar por documento
N_DOCUMENTOS = 3
N_FRAGMENTOS = 10


def parse_args():
    parser = argparse.ArgumentParser(
        description="Genera resultados.jsonl a partir de una base vectorial FAISS."
    )
    parser.add_argument("--consultas", default="consultas.jsonl",
                         help="Ruta al archivo de consultas de entrada (jsonl/json/csv).")
    parser.add_argument("--base-vectorial", default="./base_vectorial",
                         help="Ruta al directorio raiz de la base vectorial (contiene encoder_<nombre>/).")
    parser.add_argument("--salida", default="./resultados.jsonl",
                         help="Ruta del archivo de resultados a generar.")
    return parser.parse_args()


CLAVES_TEXTO = ["text", "texto", "query", "consulta", "pregunta", "question"]
CLAVES_ID = ["query_id", "id", "qid"]


def _extraer_campo(d: dict, claves, default=None):
    for k in claves:
        if k in d and d[k]:
            return d[k]
    return default


def cargar_consultas(path: Path):
    consultas = []
    if path.suffix == ".jsonl":
        for reg in kb.leer_jsonl(path):
            qid = _extraer_campo(reg, CLAVES_ID)
            texto = _extraer_campo(reg, CLAVES_TEXTO)
            if qid and texto:
                consultas.append((str(qid), str(texto)))
    elif path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        for reg in data:
            qid = _extraer_campo(reg, CLAVES_ID)
            texto = _extraer_campo(reg, CLAVES_TEXTO)
            if qid and texto:
                consultas.append((str(qid), str(texto)))
    elif path.suffix == ".csv":
        with open(path, encoding="utf-8") as f:
            for reg in csv.DictReader(f):
                qid = _extraer_campo(reg, CLAVES_ID)
                texto = _extraer_campo(reg, CLAVES_TEXTO)
                if qid and texto:
                    consultas.append((str(qid), str(texto)))
    # Orden estable q001..q050
    consultas.sort(key=lambda x: x[0])
    return consultas


def truncar_a_id_esperado(qid: str) -> str:
    return qid


def agregar_documentos(hits, metadata, top_n=N_DOCUMENTOS):
    """
    Max pooling: la puntuacion de un documento es la maxima puntuacion de
    coseno entre sus fragmentos recuperados (Seccion 8.6 del reto).
    """
    mejor_score = defaultdict(lambda: -1.0)
    for score, idx in hits:
        doc_id = metadata[idx]["doc_id"]
        if score > mejor_score[doc_id]:
            mejor_score[doc_id] = score
    ordenados = sorted(mejor_score.items(), key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in ordenados[:top_n]]


def construir_fragmentos(hits, metadata, top_n=N_FRAGMENTOS):
    fragmentos = []
    for rank, (score, idx) in enumerate(hits[:top_n], start=1):
        m = metadata[idx]
        fragmentos.append({
            "rank": rank,
            "chunk_id": m["chunk_id"],
            "doc_id": m["doc_id"],
            "text": m["texto"],
        })
    return fragmentos


def main():
    args = parse_args()
    base_dir = Path(args.base_vectorial) / kb.ENCODER_DIR_NAME
    archivo_consultas = Path(args.consultas)
    salida = Path(args.salida)

    if not (base_dir / "index.faiss").exists():
        print(f"No existe el indice en {base_dir}. Ejecuta primero build_index.py "
              f"o verifica --base-vectorial.")
        sys.exit(1)

    if not archivo_consultas.exists():
        print(f"No se encontro el archivo de consultas en {archivo_consultas}.")
        print("Verifica --consultas (jsonl/json/csv, con q001..q050).")
        sys.exit(1)

    print(f"Cargando indice y metadata desde {base_dir}...")
    index = faiss.read_index(str(base_dir / "index.faiss"))
    metadata = kb.leer_jsonl(base_dir / "metadata.jsonl")

    print(f"Cargando consultas desde {archivo_consultas}...")
    consultas = cargar_consultas(archivo_consultas)
    print(f"  {len(consultas)} consultas cargadas.")
    if len(consultas) != 50:
        print("  [!] Se esperaban 50 consultas (q001-q050); revisa el archivo de entrada.")

    print(f"Cargando encoder '{kb.ENCODER_NAME}' (backend ONNX int8, igual que en build_index.py)...")
    try:
        model = SentenceTransformer(
            kb.ENCODER_NAME, backend="onnx",
            model_kwargs={"file_name": "onnx/model_qint8_avx512_vnni.onnx"},
        )
    except Exception as e:
        print(f"  [!] No se pudo cargar el backend ONNX int8 ({e}); usando backend PyTorch.")
        model = SentenceTransformer(kb.ENCODER_NAME)

    resultados = []
    for qid, texto in consultas:
        vector = model.encode(
            [kb.QUERY_PREFIX + texto], convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        k = min(TOP_K_CANDIDATOS, index.ntotal)
        scores, idxs = index.search(vector, k)
        hits = [(float(s), int(i)) for s, i in zip(scores[0], idxs[0]) if i != -1]
        hits.sort(key=lambda x: x[0], reverse=True)

        doc_ids = agregar_documentos(hits, metadata, top_n=N_DOCUMENTOS)
        # Si el corpus tiene menos de 3 documentos relevantes, no forzamos
        # relleno artificial: se reporta el conjunto disponible.
        documents = [{"rank": r + 1, "doc_id": d} for r, d in enumerate(doc_ids)]

        fragments = construir_fragmentos(hits, metadata, top_n=N_FRAGMENTOS)

        resultados.append({
            "query_id": qid,
            "documents": documents,
            "fragments": fragments,
        })

    kb.escribir_jsonl(salida, resultados)
    print(f"\nListo. {len(resultados)} lineas escritas en {salida}")


if __name__ == "__main__":
    main()
