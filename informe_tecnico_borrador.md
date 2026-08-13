# Informe Técnico — Etapa 1, Base de Conocimiento
### CODEFEST AD ASTRA 2026 — Equipo: _______________

> Borrador de máx. 8 páginas. Completar los espacios en `[...]`, revisar
> cifras reales (número de documentos, fragmentos, tiempos) tras ejecutar
> el pipeline, y exportar a PDF antes de entregar.

## 1. Estrategia de chunking

Se utilizó una estrategia **por oración con empaquetado hasta un límite
de palabras/tokens** (sin ventana deslizante ni solapamiento):

1. El texto extraído de cada documento se segmenta en oraciones mediante
   un separador basado en puntuación (`.`, `?`, `!`) seguido de mayúscula
   o dígito.
2. Las oraciones consecutivas se agrupan de forma voraz en un fragmento
   mientras no se superen **220 palabras** ni **480 tokens** (medidos con
   el tokenizador del propio encoder). Al llegar al límite, se cierra el
   fragmento y se empieza uno nuevo con la siguiente oración.
3. Para datos tabulares (CSV/XLSX) y geoespaciales (PBF), la unidad base
   es la fila / elemento, representada como pares `columna: valor`; si una
   fila excede el límite de palabras, se divide en varios fragmentos por
   grupos de columnas (nunca a mitad de un par columna:valor).

**Justificación:** el requisito de completitud lingüística (Sección 3.3
del reto) es una restricción dura; empaquetar por oración la satisface
por construcción, sin necesidad de post-procesar los cortes. El límite de
220 palabras se fijó **por debajo** del límite de salida de 250 palabras
(Sección 9.2.1) para que **ningún fragmento indexado necesite volver a
dividirse en la etapa de recuperación** — los top-10 fragmentos se
devuelven directamente. El límite de 480 tokens deja margen bajo el tope
de 512 tokens típico de los encoders BERT, evitando truncamiento silencioso.

No se utilizó solapamiento entre chunks por simplicidad; se documenta como
posible mejora futura si se dispone de más tiempo (reduciría el riesgo de
que una idea quede dividida entre dos fragmentos consecutivos).

## 2. Encoder seleccionado

**Modelo:** `intfloat/multilingual-e5-small` (HuggingFace, licencia MIT).

| Criterio | Justificación |
|---|---|
| Soporte multilingüe | Entrenado y evaluado en más de 90 idiomas, incluyendo español, inglés y portugués — los tres idiomas del corpus. |
| Arquitectura | Encoder tipo BERT (bidireccional); no es un modelo generativo, cumple la restricción de la Sección 8.3. |
| Dimensionalidad | 384 dimensiones — bajo costo de almacenamiento y búsqueda exacta viable con `IndexFlatIP`. |
| Longitud máxima | 512 tokens, compatible con la estrategia de chunking (fragmentos ≤480 tokens). |
| Benchmarks | Modelo de la familia E5, diseñada específicamente para tareas de recuperación densa (evaluada en MTEB/BEIR). |
| Eficiencia | Variante "small" (~118M parámetros), ejecutable en CPU en tiempos razonables dado el volumen del corpus del reto. |
| Licencia | MIT. |

Se usó un **único encoder** (no se combinaron múltiples espacios
vectoriales) para minimizar la complejidad de la etapa de recuperación,
dado el tiempo disponible. Siguiendo la recomendación del modelo E5, las
consultas se codifican con el prefijo `"query: "` y los fragmentos con
`"passage: "` para maximizar la calidad de la recuperación asimétrica
pregunta-pasaje.

## 3. Índice FAISS

Se utilizó `IndexFlatIP` (producto interno exacto) sobre vectores
normalizados a norma unitaria, lo que equivale a maximizar la similitud
coseno (Sección 5.2 y 8.2 del reto). Se optó por un índice plano y exacto
—en lugar de `IndexIVFFlat` o `IndexHNSW`— porque el volumen de fragmentos
esperado para este reto no justifica el costo de ajuste (número de
clusters, `nprobe`, parámetros de grafo) que exigen los índices
aproximados, y un índice exacto elimina una fuente adicional de pérdida de
calidad en la métrica NDCG@10.

## 4. Agregación de fragmentos a nivel de documento

Para cada consulta se recuperan los `TOP_K_CANDIDATOS = 50` fragmentos más
similares por coseno. Estos se agrupan por `doc_id` y a cada documento se
le asigna la puntuación de su **mejor fragmento** (*max pooling*,
explícitamente permitido en la Sección 8.6). Los 3 documentos con mayor
puntuación agregada se reportan en el campo `documents`; los 10
fragmentos con mayor puntuación individual (dentro del mismo pool de 50
candidatos) se reportan en `fragments`.

## 5. Formatos de origen procesados

El corpus entregado por ADL consta de **1826 documentos** (459 en Fenómeno 1,
479 en Fenómeno 2, 888 en Fenómeno 3), catalogados en un índice oficial
(`Indice_Datos_Codefest.xlsx`, hoja "Inventario de Archivos") que asigna a
cada archivo un `DOC_ID` estandarizado. Se usó ese `DOC_ID` como `doc_id` y
el nombre de archivo estandarizado como `fuente`, en lugar de generar
identificadores propios, para mantener la trazabilidad con la nomenclatura
oficial del reto. Este mismo índice permitió excluir automáticamente 11
archivos de catálogo/registro (metadata del propio proceso de descarga de
ADL, p. ej. `*_catalogo.json`, `*_registro.json`) que no son documentos de
contenido.

| Formato | Herramienta | Cobertura real |
|---|---|---|
| PDF | PyMuPDF, con fallback de OCR (`pytesseract` + `tesseract-ocr`, idiomas `spa+eng`) página por página para los PDF sin capa de texto | **759 / 759 (100%)**. 48 PDF eran escaneados (imagen pura, 0 caracteres extraíbles con PyMuPDF); se recuperaron íntegramente vía OCR (ver Sección 5.2), aportando 1590 fragmentos adicionales. |
| CSV / XLSX | pandas, fila → pares columna:valor, con autodetección de delimitador | 30 / 30 (100%). Un `.csv` traía tabulaciones en vez de comas; se resolvió detectando el delimitador real en vez de asumir coma. |
| JSON | Extracción de campos conocidos (`title`, `body_text`, `body_paragraphs`, …) | 950 / 954 (99.6%). Los 4 restantes están genuinamente vacíos (logs de estado de feeds RSS, índices de caché, arrays `[]`), no es una falla de extracción. |
| PBF (mapas) | `mapbox-vector-tile` | 73 / 73 (100%). **Hallazgo relevante:** estos `.pbf` no son extractos de OpenStreetMap (como asume la Sección 2.1 del reto) sino teselas vectoriales tipo Mapbox Vector Tile (MVT), organizadas en una pirámide `tiles/<z>/<x>/<y>.pbf` (fuente: Amazon Underworld). Contienen atributos por municipio/departamento sobre presencia de grupos armados — de alta relevancia para el Fenómeno 3. |
| Markdown / TXT | Lectura directa | 1 / 1 |
| HTML | BeautifulSoup | No se recibieron archivos `.html` en el corpus final, aunque el soporte está implementado. |
| Imágenes (jpg/avif) | OCR con `pytesseract` (implementado, pero sin resultado en estos archivos) | 0 / 9 (0.5% del corpus). Portadas/figuras mayormente decorativas o gráficos sin texto reconocible; se intentó OCR pero no produjo texto útil. |

**Cobertura global:** de 1826 documentos, 1806 (98.9%) aportaron al menos un
fragmento a la base vectorial; solo 20 quedaron fuera (4 JSON vacíos + 9
imágenes sin texto reconocible + 7 volcados bibliográficos excluidos
deliberadamente, Sección 5.1), documentados con su motivo exacto — ningún
archivo se descartó en silencio.

### 5.2 OCR de PDF escaneados

48 de los 759 PDF (6.3%) no tenían capa de texto extraíble (verificado:
0 caracteres con `PyMuPDF` en todas sus páginas), en su mayoría boletines
de "Alertas Tempranas" (Fenómeno 3) y algunos reportes de otros
observatorios. Para estos casos se implementó un fallback: cada página se
renderiza como imagen (200 DPI, vía `PyMuPDF.get_pixmap`) y se le aplica
OCR con `pytesseract` (motor `tesseract` 5.5, idiomas español + inglés).
El fallback solo se activa cuando la extracción de texto normal devuelve
menos de 20 palabras, para no penalizar el rendimiento en el resto del
corpus. Los 48 PDF se recuperaron exitosamente, aportando 1590 fragmentos
nuevos (formato registrado como `pdf_ocr` en la metadata, para distinguirlos
de la extracción de texto nativo). La actualización se aplicó de forma
incremental (`entrega/add_ocr_pdfs.py`): los nuevos fragmentos se embebieron
y se agregaron al índice FAISS existente sin recalcular los ~99,000 vectores
ya calculados.

### 5.1 Exclusión deliberada de volcados bibliográficos masivos

Se excluyeron adicionalmente 7 archivos del observatorio `AI_Index_Stanford`
(fenómeno 1) que son extractos crudos de búsquedas bibliográficas en PubMed
(`pubmed-artificial-intelligence`, `pubmed-robotics`, `pubmed-machine-learning`,
`pubmed-computer-vision`, `pubmed-nlp`) y de literatura sobre COVID-19
(`lit-covid-ai-covid-literature`, duplicado en formato `.csv` y `.xlsx` con el
mismo contenido). En conjunto suman **más de 240,000 filas** (91% del volumen
tabular total del corpus) y consisten en metadatos bibliográficos (PMID,
título, revista) sin relación temática aparente con ninguna de las 50
consultas de evaluación, todas centradas en IA en defensa, seguridad espacial
y dinámicas territoriales en América Latina — no en bibliometría médica.

Indexar estos archivos íntegros habría multiplicado por ~5 el tiempo de
cómputo de embeddings (de ~1-1.5 horas a ~5 horas en CPU) sin beneficio
esperable en NDCG@10 o F1@3. Se optó por excluirlos explícitamente (quedan
registrados por nombre en `build_index.py`, con el motivo impreso en consola
al omitirlos) en lugar de truncarlos en silencio. Si se dispusiera de más
tiempo de cómputo, la extensión natural sería indexarlos completos o, como
alternativa intermedia, tomar una muestra representativa de cada uno.

## 6. Grafo de conocimiento (bonus)

Se implementó el componente opcional descrito en la Sección 7 del reto,
con un alcance deliberadamente acotado para mantener el costo de cómputo
razonable en CPU (`entrega/build_graph.py`).

**Reconocimiento de entidades (NER).** Se usó el modelo encoder
`Davlan/distilbert-base-multilingual-cased-ner-hrl` (HuggingFace, DistilBERT
multilingüe, cubre español/inglés/portugués entre otros idiomas), aplicado
sobre una **muestra acotada** de la base vectorial: como máximo 10
fragmentos por documento, **espaciados uniformemente** a lo largo del
documento (no solo los primeros). Esta decisión de muestreo se tomó tras
observar empíricamente que tomar únicamente los primeros fragmentos sesga
el grafo hacia portadas, tablas de contenido y listas de autores de los
reportes (produciendo un grafo dominado por nombres de personas poco
relevantes); espaciar la muestra a lo largo de todo el documento produjo un
grafo dominado por actores geopolíticamente relevantes (países,
organizaciones), mucho más útil para el dominio del reto. La muestra final
fue de 11,019 fragmentos (de 1758 documentos), procesados en ≈75 minutos.

**Extracción de relaciones.** Se usó la heurística de **co-ocurrencia
dentro del mismo fragmento**, explícitamente permitida en la Sección 7.2
del reto ("relaciones semánticas entre pares de entidades dentro del mismo
fragmento o párrafo"): toda pareja de entidades distintas que aparece en el
mismo chunk queda conectada por una arista `co_ocurre_con`, con peso igual
al número de fragmentos donde coinciden y con el/los `doc_id` y `chunk_id`
de evidencia como atributos, para trazabilidad hacia el texto de origen.
No se implementó clasificación de relaciones tipadas (p. ej. "desarrolla",
"regula", como en el ejemplo de la Sección 7.1) por el tiempo adicional que
requeriría un modelo de extracción de relaciones dedicado; el grafo
resultante es no dirigido, dado el carácter simétrico de la co-ocurrencia.

**Resultado:** 23,055 nodos (entidades únicas, normalizadas por texto en
minúsculas) y 290,269 aristas. Las entidades con mayor grado de conexión
son consistentes con el dominio del reto: `China`, `United States`,
`Russia`, `NASA`, `Colombia`, `Air Force`, `Ukraine`, `United Nations`,
presentes en los tres fenómenos. El grafo se exportó con
`networkx.write_graphml()` a `entrega/base_vectorial/grafo/grafo.graphml`.

**Vinculación con la base vectorial:** cada arista referencia el `doc_id` y
`chunk_id` del fragmento donde se observó la co-ocurrencia, permitiendo
recuperar el texto exacto que sustenta cada relación desde
`metadata.jsonl`. No se implementó la integración en la etapa de
recuperación descrita en la Sección 8.5 (fusión de candidatos del grafo con
resultados de FAISS vía RRF) por alcance/tiempo; `generador.py` opera
únicamente sobre el índice vectorial, conforme al pipeline obligatorio.

## 7. Cifras del corpus procesado (ejecución final)

- Documentos totales en el inventario de ADL: **1826**
- Documentos con al menos un fragmento indexado: **1806 (98.9%)**
- Documentos omitidos/excluidos: **20** = 4 JSON vacíos + 9 imágenes sin texto reconocible + 7 volcados bibliográficos excluidos deliberadamente (Sección 5.1)
- **Fragmentos totales indexados: 100,833** (99,243 del build inicial + 1590 recuperados vía OCR de PDF escaneados; sin la exclusión bibliográfica de la Sección 5.1 hubiesen sido ≈347,000)
- Dimensión del embedding: 384 (`intfloat/multilingual-e5-small`)
- Tiempo de extracción + chunking (sin embeddings): ≈2 minutos en CPU (8 núcleos)
- Tiempo de cálculo de embeddings (backend ONNX int8): ≈3.4 horas en CPU (8 núcleos), a un ritmo de ~7.8 fragmentos/segundo
- Tiempo de OCR + embeddings incrementales de los 48 PDF escaneados: ≈65 minutos
- Tiempo de construcción del grafo de conocimiento (NER sobre 11,019 fragmentos muestreados): ≈75 minutos
- Tamaño final de la base vectorial: `index.faiss` ~147 MB + `metadata.jsonl` ~132 MB
- Tamaño del grafo de conocimiento: `grafo.graphml` ~66 MB (23,055 nodos, 290,269 aristas)
- `resultados.jsonl`: 50 líneas (q001–q050), validado contra el esquema de la Sección 9 — 0 errores de esquema, 0 fragmentos que excedan 250 palabras (máximo real: 220, promedio: 195), 0 documentos duplicados dentro de una misma consulta.

## 8. Reproducibilidad

`entrega/generador.py` es determinista: dado el mismo `index.faiss` /
`metadata.jsonl` y el mismo archivo de consultas, produce siempre el mismo
`resultados.jsonl` (no hay componentes aleatorios ni generativos en la
etapa de recuperación, conforme a la Sección 8.3).
