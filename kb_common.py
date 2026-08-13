"""
kb_common.py
------------
Utilidades compartidas por build_index.py y generador.py para el reto
CODEFEST AD ASTRA 2026 - Etapa 1 (Base de Conocimiento).

Principio de diseno (para minimizar trabajo en la etapa de recuperacion):
Cada fragmento se genera YA con <= MAX_CHUNK_WORDS palabras y respetando
fronteras oracionales completas, desde el momento de la indexacion. Asi,
en generador.py no hace falta volver a partir texto: los top-10 chunks
recuperados se devuelven tal cual y siempre cumplen el limite de 250
palabras exigido en la Seccion 9.2.1 del reto.
"""
import json
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuracion global
# ---------------------------------------------------------------------------
MAX_CHUNK_WORDS = 220       # margen de seguridad bajo el limite de 250 palabras
MAX_CHUNK_TOKENS = 480      # margen de seguridad bajo el limite tipico de 512 tokens
ENCODER_NAME = "intfloat/multilingual-e5-small"
ENCODER_DIR_NAME = "encoder_e5small"   # nombre de subcarpeta en base_vectorial/

# El modelo e5 espera prefijos "query: " / "passage: " para dar su mejor
# rendimiento de recuperacion (asi lo documenta HuggingFace). Si se cambia
# de encoder por uno que no lo requiera, poner estos prefijos en "".
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

FORMATOS_TEXTO = {".pdf", ".html", ".htm", ".md", ".txt", ".json"}
FORMATOS_TABLA = {".csv", ".xlsx"}
FORMATOS_IMAGEN = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".avif"}
FORMATOS_MAPA = {".pbf"}

SENT_SPLIT_RE = re.compile(
    r'(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ0-9¿¡"«\-])'
)
WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Normalizacion y chunking generico (texto corrido)
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    """Limpieza minima: quita caracteres de control y espacios redundantes."""
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = WS_RE.sub(" ", text)
    return text.strip()


def split_sentences(text: str):
    """Separa texto en oraciones usando puntuacion como frontera."""
    text = normalize_text(text)
    if not text:
        return []
    partes = SENT_SPLIT_RE.split(text)
    return [p.strip() for p in partes if p.strip()]


def pack_sentences_to_chunks(sentences, tokenizer=None,
                              max_words=MAX_CHUNK_WORDS,
                              max_tokens=MAX_CHUNK_TOKENS):
    """
    Agrupa oraciones consecutivas en fragmentos que no superan max_words
    palabras ni max_tokens tokens, SIN partir ninguna oracion a la mitad.
    """
    chunks = []
    current, cur_words = [], 0
    for sent in sentences:
        w = len(sent.split())
        if w > max_words:
            # La propia "oracion" ya excede el limite (frecuente en texto
            # sin puntuacion clara, p. ej. celdas de datos). Se cierra lo
            # acumulado y se fuerza la division de esta unidad por si sola.
            if current:
                chunks.append(" ".join(current))
                current, cur_words = [], 0
            chunks.extend(_dividir_forzado(sent, max_words))
            continue
        candidato = " ".join(current + [sent])
        excede_palabras = current and (cur_words + w > max_words)
        excede_tokens = (
            current and tokenizer is not None
            and _tok_len(tokenizer, candidato) > max_tokens
        )
        if excede_palabras or excede_tokens:
            chunks.append(" ".join(current))
            current, cur_words = [], 0
        current.append(sent)
        cur_words += w
    if current:
        chunks.append(" ".join(current))
    return chunks


def _tok_len(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=True)["input_ids"])


SECONDARY_SPLIT_RE = re.compile(r"(?<=[,;])\s+")


def _dividir_forzado(texto, max_words):
    """
    Garantia de ultimo recurso: ningun fragmento debe superar max_words
    palabras (Seccion 9.2.1 del reto). Se intenta, en orden de preferencia:
    1) fronteras oracionales (si el texto contiene mas de una oracion),
    2) fronteras secundarias de coma/punto y coma,
    3) como ultimo recurso, corte directo por palabras.
    Los casos (1) y (2) no violan el requisito de completitud linguistica;
    el caso (3) solo se alcanza con texto sin puntuacion util (p. ej. una
    celda de datos con una cadena continua), donde no existe una frontera
    oracional real que respetar.
    """
    palabras = texto.split()
    if len(palabras) <= max_words:
        return [texto]

    oraciones = split_sentences(texto)
    if len(oraciones) > 1:
        return pack_sentences_to_chunks(oraciones, max_words=max_words)

    partes = [p.strip() for p in SECONDARY_SPLIT_RE.split(texto) if p.strip()]
    if len(partes) > 1:
        return pack_sentences_to_chunks(partes, max_words=max_words)

    return [" ".join(palabras[i:i + max_words])
            for i in range(0, len(palabras), max_words)]


# ---------------------------------------------------------------------------
# Chunking para datos tabulares (CSV/XLSX) y geoespaciales (PBF):
# listas de pares "columna: valor"
# ---------------------------------------------------------------------------
def pack_pairs_to_chunks(pairs, max_words=MAX_CHUNK_WORDS, sep=" | "):
    """
    Agrupa pares 'campo: valor' en fragmentos <= max_words palabras.
    Nota: el conteo se recalcula sobre la cadena ya unida con `sep` (en vez
    de sumar palabras por par) porque un separador visible como " | "
    introduce un token adicional en cada union; sumar los conteos
    individuales subestimaria el total real y permitiria fragmentos que
    exceden el limite.
    """
    chunks = []
    current = []
    for pair in pairs:
        w = len(pair.split())
        if w > max_words:
            # Un solo par (p. ej. una celda con texto largo tipo abstract)
            # ya excede el limite: se cierra lo acumulado y se fuerza su
            # propia division (respetando oraciones si las contiene).
            if current:
                chunks.append(sep.join(current))
                current = []
            chunks.extend(_dividir_forzado(pair, max_words))
            continue
        candidato = sep.join(current + [pair])
        if current and len(candidato.split()) > max_words:
            chunks.append(sep.join(current))
            current = []
        current.append(pair)
    if current:
        chunks.append(sep.join(current))
    return chunks


# ---------------------------------------------------------------------------
# Extraccion de texto por formato
# ---------------------------------------------------------------------------
def extraer_texto_pdf(path: Path) -> str:
    import fitz  # PyMuPDF
    partes = []
    with fitz.open(path) as doc:
        for page in doc:
            partes.append(page.get_text("text"))
    return "\n".join(partes)


def extraer_texto_pdf_ocr(path: Path, dpi: int = 200):
    """
    Fallback para PDF escaneados (sin capa de texto): renderiza cada
    pagina como imagen y le aplica OCR. Devuelve None si pytesseract/
    Pillow o el binario `tesseract` no estan disponibles, o si la
    extraccion falla.
    """
    try:
        import fitz  # PyMuPDF
        import pytesseract
        from PIL import Image
        import io
    except ImportError:
        return None
    try:
        partes = []
        with fitz.open(path) as doc:
            zoom = dpi / 72
            matriz = fitz.Matrix(zoom, zoom)
            for page in doc:
                pix = page.get_pixmap(matrix=matriz)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                partes.append(pytesseract.image_to_string(img, lang="spa+eng"))
        return "\n".join(partes)
    except Exception:
        return None


def extraer_texto_html(path: Path) -> str:
    from bs4 import BeautifulSoup
    html = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def extraer_texto_md_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


# Campos habituales de cuerpo de texto en JSON de articulos/paginas web
JSON_CAMPOS_TEXTO = ["title", "titulo", "body_text", "body_paragraphs",
                     "text", "content", "cuerpo", "texto", "description"]
JSON_CAMPOS_METADATA = {"url", "date", "fecha", "authors", "autores",
                         "tags", "id", "lang", "idioma"}


def extraer_texto_json(path: Path) -> str:
    """
    Interpreta el JSON y concatena los campos de texto conocidos,
    respetando su orden de aparicion. Si el cuerpo es una lista de
    parrafos, se unen preservando el orden.
    """
    data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    registros = data if isinstance(data, list) else [data]
    partes = []
    for reg in registros:
        if not isinstance(reg, dict):
            partes.append(str(reg))
            continue
        for campo in JSON_CAMPOS_TEXTO:
            if campo not in reg:
                continue
            valor = reg[campo]
            if isinstance(valor, list):
                partes.extend(str(v) for v in valor if v)
            elif valor:
                partes.append(str(valor))
        if not partes:
            # Fallback: si no hay campos conocidos, usar cualquier valor
            # de tipo string que no sea metadata descriptiva.
            for k, v in reg.items():
                if k in JSON_CAMPOS_METADATA:
                    continue
                if isinstance(v, str) and len(v.split()) > 3:
                    partes.append(v)
    return "\n".join(partes)


def extraer_texto_imagen(path: Path):
    """
    OCR opcional. Devuelve None si pytesseract/Pillow no estan instalados,
    o si la imagen no se pudo abrir/reconocer (p. ej. formatos poco
    comunes como .avif sin el plugin correspondiente de Pillow).
    """
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return None
    try:
        return pytesseract.image_to_string(Image.open(path), lang="spa+eng")
    except Exception:
        return None


def extraer_filas_tabla(path: Path):
    """
    Lee CSV/XLSX y devuelve una lista de filas, cada una como lista de
    strings 'columna: valor' (celdas vacias omitidas).

    Algunos archivos con extension .csv del corpus en realidad usan TAB
    como delimitador (TSV disfrazado de CSV); por eso se usa sep=None con
    engine='python', que autodetecta el delimitador real (coma, tab, etc.)
    en lugar de asumir coma.
    """
    import pandas as pd
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False,
                          sep=None, engine="python")
    else:
        df = pd.read_excel(path, dtype=str)
    filas = []
    for _, row in df.iterrows():
        pares = [f"{col}: {val}" for col, val in row.items()
                  if str(val).strip() not in ("", "nan", "NaN")]
        if pares:
            filas.append(pares)
    return filas


def extraer_elementos_pbf(path: Path):
    """
    Decodifica un archivo .pbf del corpus. NOTA: los .pbf de este reto no
    son extractos de OpenStreetMap sino teselas vectoriales (Mapbox Vector
    Tiles / MVT), organizadas en una piramide tiles/<z>/<x>/<y>.pbf. Cada
    tesela contiene una o mas capas con features (geometria + atributos
    tipo columna:valor, p. ej. pais/departamento/presencia de grupos
    armados). Se usa la libreria `mapbox_vector_tile` para decodificar.

    Devuelve una lista de elementos, cada uno como lista de pares
    'capa.atributo: valor'. Deduplica por (capa, fid) dentro del mismo
    archivo, ya que una misma entidad puede quedar repetida si su
    geometria atraviesa mas de una parte de la tesela. Devuelve None si
    la libreria no esta instalada.
    """
    try:
        import mapbox_vector_tile
    except ImportError:
        return None
    try:
        tile = mapbox_vector_tile.decode(path.read_bytes())
    except Exception:
        return None

    elementos = []
    vistos = set()
    for capa_nombre, contenido in tile.items():
        for feat in contenido.get("features", []):
            props = feat.get("properties", {})
            fid = props.get("fid", id(feat))
            clave = (capa_nombre, fid)
            if clave in vistos:
                continue
            vistos.add(clave)
            pares = [f"{capa_nombre}.{k}: {v}" for k, v in props.items()
                      if str(v).strip() not in ("", "nan", "None")]
            if pares:
                elementos.append(pares)
    return elementos


# ---------------------------------------------------------------------------
# I/O de metadata (JSON Lines)
# ---------------------------------------------------------------------------
def escribir_jsonl(path: Path, registros):
    with open(path, "w", encoding="utf-8") as f:
        for reg in registros:
            f.write(json.dumps(reg, ensure_ascii=False) + "\n")


def leer_jsonl(path: Path):
    registros = []
    with open(path, "r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if linea:
                registros.append(json.loads(linea))
    return registros


def contar_palabras(texto: str) -> int:
    return len(texto.split())
