"""
build_index.py
---------------
Construye la base de conocimiento vectorial (Etapa 1, CODEFEST AD ASTRA
2026) a partir de los documentos provistos por ADL.

Fuente de verdad de los documentos: el indice oficial entregado por ADL
    data/Indice_Datos_Codefest.xlsx  (hoja "Inventario de Archivos")
que asigna a cada archivo un DOC_ID, un nombre estandarizado ("fuente") y
el fenomeno al que pertenece. Usar este inventario en vez de descubrir
archivos "a mano" tiene dos ventajas: (1) el doc_id y la fuente quedan
alineados con la nomenclatura oficial de ADL, y (2) excluye automaticamente
los archivos de catalogo/registro/indice que ADL incluyo como metadata de
su propio proceso de descarga y que NO son documentos de contenido
(p. ej. *_catalogo.json, *_registro.json, FASE ORDENADA CODEFEST.xlsx).

Si el inventario no esta presente, el script cae a un modo de respaldo que
recorre data/raw/fenomeno_<n>/ y genera doc_id secuenciales (DOC-0001, ...).

Exclusion deliberada de volcados bibliograficos masivos: 7 archivos del
observatorio AI_Index_Stanford son extractos crudos de busquedas en PubMed
(articulos indexados por "artificial-intelligence", "robotics",
"machine-learning", "computer-vision", "nlp") y de literatura sobre COVID,
con 240,000+ filas en total (91% del volumen tabular de todo el corpus).
Son metadatos bibliograficos (PMID, titulo, revista) sin relacion tematica
aparente con las 50 consultas del reto (IA en defensa, seguridad espacial,
dinamicas territoriales), y uno de ellos esta duplicado en dos formatos
(csv y xlsx con el mismo contenido). Indexarlos completos multiplicaria el
tiempo de embeddings por ~5x sin beneficio esperado en NDCG@10/F1@3. Se
excluyen explicitamente (ver EXCLUSIONES abajo) en vez de limitarse en
silencio; decision documentada tambien en informe_tecnico_borrador.md.

Entrada esperada:
    data/Indice_Datos_Codefest.xlsx
    data/raw/fenomeno_1/...   (archivos originales, tal como los entrega ADL)
    data/raw/fenomeno_2/...
    data/raw/fenomeno_3/...

Salida:
    entrega/base_vectorial/encoder_e5small/index.faiss
    entrega/base_vectorial/encoder_e5small/metadata.jsonl

Ejecutar una sola vez (o cada vez que cambie el corpus):
    python entrega/build_index.py
"""
import os
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

import kb_common as kb

# Usar todos los nucleos disponibles para acelerar el calculo de embeddings
# en CPU (por defecto, torch a veces solo usa la mitad).
_ncores = os.cpu_count() or 4
torch.set_num_threads(_ncores)

RAIZ = Path(__file__).resolve().parent.parent
DATA_RAW = RAIZ / "data" / "raw"
RUTA_INVENTARIO = RAIZ / "data" / "Indice_Datos_Codefest.xlsx"
SALIDA_DIR = RAIZ / "entrega" / "base_vectorial" / kb.ENCODER_DIR_NAME

FENOMENO_CODIGO = {"F1": 1, "F2": 2, "F3": 3}
FENOMENO_CARPETA = {1: "fenomeno_1", 2: "fenomeno_2", 3: "fenomeno_3"}

# Volcados bibliograficos masivos excluidos deliberadamente (ver docstring
# del modulo para la justificacion completa). Clave: nombre de archivo
# ("fuente"); valor: motivo, para dejar constancia explicita en el log.
EXCLUSIONES = {
    "AIINDEX_pubmed-artificial-intelligence-csv.csv":
        "volcado bibliografico PubMed (111,775 filas), sin relacion tematica aparente con las 50 consultas del reto",
    "AIINDEX_pubmed-robotics-csv.csv":
        "volcado bibliografico PubMed (61,521 filas), idem",
    "AIINDEX_pubmed-machine-learning-csv.csv":
        "volcado bibliografico PubMed (46,514 filas), idem",
    "AIINDEX_pubmed-computer-vision-csv.csv":
        "volcado bibliografico PubMed (12,020 filas), idem",
    "AIINDEX_pubmed-nlp-csv.csv":
        "volcado bibliografico PubMed (6,822 filas), idem",
    "AIINDEX_lit-covid-ai-covid-literature-csv.csv":
        "volcado bibliografico sobre literatura COVID (8,866 filas); ademas duplicado en formato xlsx",
    "AIINDEX_lit-covid-ai-covid-literature-xlsx.xlsx":
        "volcado bibliografico sobre literatura COVID (8,866 filas); duplicado del .csv anterior",
}


def cargar_inventario():
    """
    Lee data/Indice_Datos_Codefest.xlsx y devuelve una lista de dicts
    {path, doc_id, fuente, fenomeno} — uno por cada archivo de contenido
    reconocido oficialmente por ADL. Devuelve None si el inventario no
    existe (para permitir el modo de respaldo).
    """
    if not RUTA_INVENTARIO.exists():
        return None
    df = pd.read_excel(RUTA_INVENTARIO, sheet_name="Inventario de Archivos")
    docs = []
    for _, row in df.iterrows():
        fenomeno = FENOMENO_CODIGO.get(str(row["Fenómeno"]).strip())
        if fenomeno is None:
            continue
        carpeta_fenomeno = FENOMENO_CARPETA[fenomeno]
        path = DATA_RAW / carpeta_fenomeno / row["Carpeta"] / row["Nombre estandarizado"]
        docs.append({
            "path": path,
            "doc_id": str(row["DOC_ID"]),
            "fuente": str(row["Nombre estandarizado"]),
            "fenomeno": fenomeno,
        })
    return docs


def descubrir_documentos_respaldo():
    """
    Modo de respaldo (sin inventario de ADL): recorre data/raw/fenomeno_<n>/
    recursivamente y asigna doc_id secuenciales.
    """
    docs = []
    contador = 0
    for fenomeno_dir in sorted(DATA_RAW.glob("fenomeno_*")):
        if not fenomeno_dir.is_dir():
            continue
        try:
            fenomeno = int(fenomeno_dir.name.split("_")[-1])
        except ValueError:
            fenomeno = 0
        for path in sorted(fenomeno_dir.rglob("*")):
            if path.is_file() and not path.name.endswith(":Zone.Identifier"):
                contador += 1
                docs.append({
                    "path": path,
                    "doc_id": f"DOC-{contador:04d}",
                    "fuente": path.name,
                    "fenomeno": fenomeno,
                })
    return docs


def procesar_documento(doc: dict, tokenizer):
    """
    Devuelve una lista de dicts de metadata (Tabla 1 del reto) para todos
    los fragmentos de un documento, o [] si el formato no es soportado,
    el archivo no existe, o no se pudo extraer contenido.
    """
    path = doc["path"]
    doc_id, fuente, fenomeno = doc["doc_id"], doc["fuente"], doc["fenomeno"]

    if fuente in EXCLUSIONES:
        print(f"  [excluido] {fuente}: {EXCLUSIONES[fuente]}.")
        return []

    if not path.exists():
        print(f"  [omitido] {fuente}: archivo listado en el inventario pero no encontrado en disco ({path}).")
        return []

    ext = path.suffix.lower()
    registros = []

    if ext in kb.FORMATOS_TEXTO:
        if ext == ".pdf":
            texto = kb.extraer_texto_pdf(path)
            formato = "pdf"
            if len(texto.split()) < 20:
                # PDF probablemente escaneado (sin capa de texto real):
                # se intenta OCR pagina por pagina como fallback.
                texto_ocr = kb.extraer_texto_pdf_ocr(path)
                if texto_ocr and len(texto_ocr.split()) >= 20:
                    texto = texto_ocr
                    formato = "pdf_ocr"
                else:
                    print(f"  [omitido] {fuente}: PDF sin texto extraible y OCR no disponible/sin resultado "
                          f"(instala tesseract-ocr + pytesseract + Pillow para habilitarlo).")
                    return []
        elif ext in (".html", ".htm"):
            texto = kb.extraer_texto_html(path)
            formato = "html"
        elif ext == ".json":
            texto = kb.extraer_texto_json(path)
            formato = "json"
        else:
            texto = kb.extraer_texto_md_txt(path)
            formato = "md" if ext == ".md" else "txt"

        oraciones = kb.split_sentences(texto)
        chunks = kb.pack_sentences_to_chunks(oraciones, tokenizer=tokenizer)
        for pos, chunk_texto in enumerate(chunks):
            registros.append(_registro(doc_id, fenomeno, fuente, formato,
                                        pos, chunk_texto, tokenizer))

    elif ext in kb.FORMATOS_TABLA:
        formato = "csv" if ext == ".csv" else "xlsx"
        filas = kb.extraer_filas_tabla(path)
        pos = 0
        for pares_fila in filas:
            for chunk_texto in kb.pack_pairs_to_chunks(pares_fila):
                registros.append(_registro(doc_id, fenomeno, fuente, formato,
                                            pos, chunk_texto, tokenizer))
                pos += 1

    elif ext in kb.FORMATOS_IMAGEN:
        texto = kb.extraer_texto_imagen(path)
        if not texto or not texto.strip():
            print(f"  [omitido] {fuente}: sin texto reconocible (OCR no instalado o imagen sin texto).")
            return []
        formato = "img"
        oraciones = kb.split_sentences(texto)
        chunks = kb.pack_sentences_to_chunks(oraciones, tokenizer=tokenizer)
        for pos, chunk_texto in enumerate(chunks):
            registros.append(_registro(doc_id, fenomeno, fuente, formato,
                                        pos, chunk_texto, tokenizer))

    elif ext in kb.FORMATOS_MAPA:
        elementos = kb.extraer_elementos_pbf(path)
        if elementos is None:
            print(f"  [omitido] {fuente}: mapbox_vector_tile no instalado (lectura .pbf).")
            return []
        formato = "pbf"
        pos = 0
        for pares_elem in elementos:
            for chunk_texto in kb.pack_pairs_to_chunks(pares_elem):
                registros.append(_registro(doc_id, fenomeno, fuente, formato,
                                            pos, chunk_texto, tokenizer))
                pos += 1
    else:
        print(f"  [omitido] {fuente}: extension '{ext}' no soportada.")
        return []

    return registros


def _registro(doc_id, fenomeno, fuente, formato, posicion, texto, tokenizer):
    texto = kb.normalize_text(texto)
    return {
        "doc_id": doc_id,
        "chunk_id": f"{doc_id}-chunk-{posicion:04d}",
        "fuente": fuente,
        "formato": formato,
        "fenomeno": fenomeno,
        "posicion": posicion,
        "num_tokens": kb._tok_len(tokenizer, texto),
        "texto": texto,
    }


def main():
    inventario = cargar_inventario()
    if inventario is not None:
        docs = inventario
        print(f"Indice oficial de ADL cargado: {len(docs)} documentos listados en {RUTA_INVENTARIO.name}.")
    else:
        docs = descubrir_documentos_respaldo()
        print(f"[!] No se encontro {RUTA_INVENTARIO.name}; se descubrieron {len(docs)} "
              f"documentos recorriendo data/raw/ (doc_id generados automaticamente).")

    if not docs:
        print(f"No se encontraron documentos. Revisa data/raw/ y {RUTA_INVENTARIO}.")
        sys.exit(1)

    print(f"Cargando encoder '{kb.ENCODER_NAME}' (backend ONNX int8, mas rapido en CPU)...")
    try:
        model = SentenceTransformer(
            kb.ENCODER_NAME, backend="onnx",
            model_kwargs={"file_name": "onnx/model_qint8_avx512_vnni.onnx"},
        )
    except Exception as e:
        print(f"  [!] No se pudo cargar el backend ONNX int8 ({e}); usando backend PyTorch (mas lento).")
        model = SentenceTransformer(kb.ENCODER_NAME)
    tokenizer = model.tokenizer

    print(f"Procesando {len(docs)} documentos...")
    metadata = []
    omitidos = 0
    for i, doc in enumerate(docs, start=1):
        registros = procesar_documento(doc, tokenizer)
        if registros:
            metadata.extend(registros)
        else:
            omitidos += 1
        if i % 200 == 0 or i == len(docs):
            print(f"  ... {i}/{len(docs)} documentos procesados "
                  f"({len(metadata)} fragmentos, {omitidos} archivos omitidos hasta ahora)")

    if not metadata:
        print("No se generaron fragmentos. Revisa los formatos de entrada.")
        sys.exit(1)

    print(f"\nTotal de documentos con contenido indexado: {len(docs) - omitidos} "
          f"(omitidos/excluidos: {omitidos})")
    print(f"Total de fragmentos generados: {len(metadata)}")

    SALIDA_DIR.mkdir(parents=True, exist_ok=True)
    # metadata.jsonl no depende del progreso de los embeddings: se escribe
    # completo de una vez, para que quede disponible aunque el calculo de
    # embeddings se interrumpa.
    kb.escribir_jsonl(SALIDA_DIR / "metadata.jsonl", metadata)

    textos = [kb.PASSAGE_PREFIX + m["texto"] for m in metadata]
    checkpoint_path = SALIDA_DIR / "index.faiss"
    progreso_path = SALIDA_DIR / ".progreso_embeddings.txt"

    # Reanudacion: si existe un checkpoint previo (p. ej. porque el proceso
    # se interrumpio), se continua desde ahi en vez de recalcular todo.
    inicio, index = 0, None
    if checkpoint_path.exists() and progreso_path.exists():
        try:
            inicio_previo = int(progreso_path.read_text().strip())
            index_previo = faiss.read_index(str(checkpoint_path))
            if index_previo.ntotal == inicio_previo:
                inicio, index = inicio_previo, index_previo
                print(f"Checkpoint previo detectado: reanudando desde el fragmento "
                      f"{inicio}/{len(textos)}.")
            else:
                print(f"  [!] Checkpoint previo inconsistente ({index_previo.ntotal} vectores "
                      f"vs progreso {inicio_previo}); se reinicia desde cero.")
        except Exception as e:
            print(f"  [!] No se pudo leer el checkpoint previo ({e}); se reinicia desde cero.")

    print(f"Calculando embeddings ({len(textos) - inicio} fragmentos pendientes de {len(textos)})...")
    BLOQUE = 2000  # cada cuantos fragmentos se guarda un checkpoint a disco
    t0 = time.time()
    for ini in range(inicio, len(textos), BLOQUE):
        fin = min(ini + BLOQUE, len(textos))
        emb = model.encode(
            textos[ini:fin], batch_size=64, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype(np.float32)
        if index is None:
            index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        faiss.write_index(index, str(checkpoint_path))
        progreso_path.write_text(str(index.ntotal))

        transcurrido = time.time() - t0
        ritmo = (fin - inicio) / transcurrido if transcurrido > 0 else 0
        restante_min = (len(textos) - fin) / ritmo / 60 if ritmo > 0 else float("nan")
        print(f"  ... embeddings {fin}/{len(textos)} "
              f"({ritmo:.1f} frag/s, ~{restante_min:.0f} min restantes)")

    progreso_path.unlink(missing_ok=True)

    print(f"\nListo. Indice guardado en: {SALIDA_DIR}")
    print(f"  - index.faiss    ({index.ntotal} vectores)")
    print(f"  - metadata.jsonl ({len(metadata)} lineas)")


if __name__ == "__main__":
    main()
