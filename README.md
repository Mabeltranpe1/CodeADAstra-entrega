# CODEFEST AD ASTRA 2026 — Entrega Etapa 1 (Base de Conocimiento)

Entregable del equipo **KunturUN** para la Etapa 1 (fase virtual) del CODEFEST
AD ASTRA 2026: base de conocimiento vectorial construida con FAISS a partir
de las fuentes provistas por ADL para los tres fenómenos del reto, más el
componente bonus de grafo de conocimiento.

## Estructura (según la Sección 1.4 de la especificación técnica)

```
entrega/
├── resultados.jsonl          # 50 líneas (q001-q050), esquema de la Sección 9
├── generador.py               # script de recuperación (entregable obligatorio)
├── consultas.jsonl            # las 50 consultas de evaluación provistas
├── informe_tecnico.pdf        # documento técnico (decisiones de diseño)
├── informe_tecnico.tex        # fuente LaTeX del documento técnico
├── requirements.txt
├── kb_common.py                # utilidades compartidas (extracción + chunking)
├── build_index.py              # construye la base vectorial (usa el corpus completo de ADL, no incluido aquí)
├── add_ocr_pdfs.py             # actualización incremental: OCR de PDF escaneados
├── build_graph.py              # construye el grafo de conocimiento (bonus)
└── base_vectorial/
    ├── encoder_e5small/
    │   ├── index.faiss         # índice FAISS (IndexFlatIP, vectores normalizados)
    │   └── metadata.jsonl      # metadata por fragmento (Tabla 2 del reto)
    └── grafo/
        └── grafo.graphml       # grafo de conocimiento (componente bonus)
```

## Decisiones de diseño (resumen)

| Decisión | Elección | Por qué |
|---|---|---|
| Encoder | `intfloat/multilingual-e5-small` (1 solo), backend ONNX int8 | Multilingüe ES/EN/PT, orientado a *retrieval*, liviano, licencia MIT. |
| Índice FAISS | `IndexFlatIP` + vectores normalizados | Exacto, cero *tuning*, suficiente para el volumen del reto (recomendado en la Sección 5.2 de la especificación). |
| Chunking | Por oración, empaquetadas hasta 220 palabras / 480 tokens | Nunca corta oraciones (Sección 3.3) y cumple el límite de 250 palabras exigido en la salida desde la propia indexación. |
| Agregación a documento | *Max pooling* (mejor fragmento por `doc_id`) | Estrategia explícitamente permitida (Sección 8.6). |
| Grafo de conocimiento | ✅ Implementado (bonus) | NER + relaciones por co-ocurrencia en el mismo chunk. 23,055 nodos, 290,269 aristas. |

Detalle completo y justificación de cada decisión en `informe_tecnico.pdf`.

## Cómo reproducir `resultados.jsonl`

El script se invoca desde la raíz de este directorio (`entrega/`), sin
argumentos:

```bash
pip install -r requirements.txt
python generador.py
```

Esto es equivalente a:

```bash
python generador.py --consultas consultas.jsonl \
                     --base-vectorial ./base_vectorial \
                     --salida resultados.jsonl
```

El script carga `base_vectorial/encoder_e5small/index.faiss` y
`metadata.jsonl`, codifica cada consulta con el mismo encoder usado en la
indexación, busca en FAISS y escribe `resultados.jsonl` con los 3
documentos y 10 fragmentos más relevantes por consulta. La ejecución es
determinista: dos corridas consecutivas producen exactamente el mismo
archivo.

## Sobre los demás scripts

`build_index.py`, `add_ocr_pdfs.py` y `build_graph.py` documentan cómo se
construyó la base vectorial y el grafo a partir del corpus completo
provisto por ADL (~1826 documentos, PDF/HTML/JSON/CSV/XLSX/PBF/imágenes).
Ese corpus no se incluye en este repositorio por su tamaño; estos scripts
se entregan con fines de trazabilidad y auditoría del proceso descrito en
el documento técnico. El único script cuya ejecución está garantizada de
forma autocontenida en este directorio, tal como exige la Sección 1.5 de
la especificación, es `generador.py`.
