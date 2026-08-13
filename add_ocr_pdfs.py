"""
add_ocr_pdfs.py
----------------
Actualizacion incremental de la base vectorial: reintenta la extraccion de
los PDF que quedaron sin fragmentos en el build original (tipicamente PDF
escaneados sin capa de texto), esta vez con el fallback de OCR habilitado
(ver kb_common.extraer_texto_pdf_ocr). Los nuevos fragmentos se agregan al
`index.faiss` / `metadata.jsonl` ya existentes, SIN recalcular los ~99,000
embeddings previos (evita repetir las ~3.4 horas del build completo).

Requiere que build_index.py ya se haya ejecutado al menos una vez (debe
existir entrega/base_vectorial/encoder_e5small/index.faiss).
Requiere el binario `tesseract` instalado (sudo apt install tesseract-ocr
tesseract-ocr-spa) y las librerias pytesseract + Pillow (pip).

Ejecutar:
    python entrega/add_ocr_pdfs.py
"""
import sys
import time
from pathlib import Path

import faiss
import numpy as np

import kb_common as kb
import build_index as bi

SALIDA_DIR = bi.SALIDA_DIR


def main():
    index_path = SALIDA_DIR / "index.faiss"
    metadata_path = SALIDA_DIR / "metadata.jsonl"
    if not index_path.exists() or not metadata_path.exists():
        print("No existe una base vectorial previa. Ejecuta primero build_index.py.")
        sys.exit(1)

    print("Verificando disponibilidad de tesseract...")
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
    except Exception as e:
        print(f"[!] El binario 'tesseract' no esta disponible ({e}).")
        print("    Instala con: sudo apt install tesseract-ocr tesseract-ocr-spa")
        sys.exit(1)
    print("  tesseract OK.")

    index = faiss.read_index(str(index_path))
    metadata = kb.leer_jsonl(metadata_path)
    print(f"Base vectorial actual: {index.ntotal} vectores, {len(metadata)} lineas de metadata.")

    doc_ids_indexados = {m["doc_id"] for m in metadata}

    docs = bi.cargar_inventario() or bi.descubrir_documentos_respaldo()
    pdfs = [d for d in docs if d["path"].suffix.lower() == ".pdf"
            and d["doc_id"] not in doc_ids_indexados]
    print(f"PDF candidatos (sin fragmentos en la base actual): {len(pdfs)}")

    print(f"Cargando encoder '{kb.ENCODER_NAME}' (backend ONNX int8, igual que el resto del pipeline)...")
    from sentence_transformers import SentenceTransformer
    try:
        model = SentenceTransformer(
            kb.ENCODER_NAME, backend="onnx",
            model_kwargs={"file_name": "onnx/model_qint8_avx512_vnni.onnx"},
        )
    except Exception as e:
        print(f"  [!] No se pudo cargar ONNX int8 ({e}); usando backend PyTorch.")
        model = SentenceTransformer(kb.ENCODER_NAME)
    tokenizer = model.tokenizer

    nuevos_registros = []
    t0 = time.time()
    for i, d in enumerate(pdfs, 1):
        regs = bi.procesar_documento(d, tokenizer)
        if regs:
            nuevos_registros.extend(regs)
        if i % 10 == 0 or i == len(pdfs):
            print(f"  ... OCR {i}/{len(pdfs)} PDF procesados "
                  f"({len(nuevos_registros)} fragmentos nuevos, {time.time()-t0:.0f}s)")

    if not nuevos_registros:
        print("\nNingun PDF produjo texto adicional via OCR. No hay nada que agregar.")
        sys.exit(0)

    print(f"\nTotal de fragmentos nuevos via OCR: {len(nuevos_registros)}")
    print("Calculando embeddings de los fragmentos nuevos...")
    textos = [kb.PASSAGE_PREFIX + m["texto"] for m in nuevos_registros]
    emb = model.encode(
        textos, batch_size=64, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True,
    ).astype(np.float32)

    index.add(emb)
    metadata.extend(nuevos_registros)

    faiss.write_index(index, str(index_path))
    kb.escribir_jsonl(metadata_path, metadata)

    print(f"\nListo. Base vectorial actualizada en: {SALIDA_DIR}")
    print(f"  - index.faiss    ({index.ntotal} vectores, +{len(nuevos_registros)})")
    print(f"  - metadata.jsonl ({len(metadata)} lineas)")
    print("\nRecuerda volver a ejecutar generador.py para que resultados.jsonl "
          "refleje los nuevos documentos disponibles.")


if __name__ == "__main__":
    main()
