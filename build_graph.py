"""
build_graph.py
---------------
Componente bonus (Seccion 7 del reto): construye un grafo de conocimiento
a partir de los fragmentos ya indexados en la base vectorial.

Metodologia (deliberadamente simple, ver informe_tecnico para la
justificacion completa):
  1. Reconocimiento de entidades (NER) con un modelo encoder multilingue
     (`Davlan/distilbert-base-multilingual-cased-ner-hrl`, cubre espanol,
     ingles y portugues) sobre una MUESTRA acotada de los fragmentos ya
     generados por build_index.py (no sobre los ~99,000 completos, por
     costo de computo en CPU).
  2. Extraccion de relaciones por CO-OCURRENCIA dentro del mismo fragmento:
     dos entidades que aparecen en el mismo chunk quedan conectadas por una
     arista "co_ocurre_con" (heuristica explicitamente permitida en la
     Seccion 7.2 del reto: "relaciones semanticas entre pares de entidades
     dentro del mismo fragmento o parrafo").
  3. Cada arista conserva como evidencia el/los doc_id y chunk_id de origen,
     para permitir trazabilidad hacia el texto que sustenta la relacion.
  4. El grafo (no dirigido, por la naturaleza simetrica de "co-ocurre con")
     se exporta a GraphML con networkx.write_graphml().

Muestreo: para acotar el tiempo de computo, se toman como maximo
CHUNKS_POR_DOC fragmentos por documento (los de menor `posicion`, es decir
los primeros del documento), evitando que documentos muy largos (p. ej.
teselas PBF o CSV de miles de filas) dominen el presupuesto de computo.

Entrada:
    entrega/base_vectorial/encoder_e5small/metadata.jsonl

Salida:
    entrega/base_vectorial/grafo/grafo.graphml

Ejecutar (despues de build_index.py):
    python entrega/build_graph.py
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx

import kb_common as kb
import build_index as bi

NER_MODEL = "Davlan/distilbert-base-multilingual-cased-ner-hrl"
CHUNKS_POR_DOC = 10          # tope de fragmentos considerados por documento
MIN_LARGO_ENTIDAD = 3        # se ignoran entidades de 1-2 caracteres (ruido)
SALIDA_GRAFO = Path(__file__).resolve().parent / "base_vectorial" / "grafo" / "grafo.graphml"
METADATA_PATH = bi.SALIDA_DIR / "metadata.jsonl"


def seleccionar_muestra(metadata):
    """
    Se toman como maximo CHUNKS_POR_DOC fragmentos por doc_id, espaciados
    uniformemente a lo largo del documento (no solo los primeros). Tomar
    unicamente los primeros fragmentos sesga la muestra hacia portadas,
    tablas de contenido y listas de autores (probado empiricamente: producia
    un grafo dominado por nombres de autores de reportes en vez de actores
    relevantes como paises u organizaciones), asi que se distribuyen los
    indices con un paso uniforme sobre toda la extension del documento.
    """
    por_doc = defaultdict(list)
    for m in metadata:
        por_doc[m["doc_id"]].append(m)
    muestra = []
    for chunks_doc in por_doc.values():
        chunks_doc.sort(key=lambda m: m["posicion"])
        n = len(chunks_doc)
        if n <= CHUNKS_POR_DOC:
            muestra.extend(chunks_doc)
        else:
            paso = n / CHUNKS_POR_DOC
            indices = {int(j * paso) for j in range(CHUNKS_POR_DOC)}
            muestra.extend(chunks_doc[i] for i in sorted(indices))
    return muestra


def normalizar_entidad(texto):
    return " ".join(texto.strip().lower().split())


def main():
    if not METADATA_PATH.exists():
        print(f"No existe {METADATA_PATH}. Ejecuta primero build_index.py.")
        sys.exit(1)

    print(f"Cargando metadata desde {METADATA_PATH}...")
    metadata = kb.leer_jsonl(METADATA_PATH)
    print(f"  {len(metadata)} fragmentos totales en la base vectorial.")

    muestra = seleccionar_muestra(metadata)
    print(f"Muestra para NER (maximo {CHUNKS_POR_DOC} fragmentos/documento): "
          f"{len(muestra)} fragmentos de {len(set(m['doc_id'] for m in metadata))} documentos.")

    print(f"Cargando modelo NER '{NER_MODEL}'...")
    from transformers import pipeline
    ner = pipeline("ner", model=NER_MODEL, aggregation_strategy="simple")

    G = nx.Graph()
    t0 = time.time()
    for i, m in enumerate(muestra, 1):
        try:
            entidades = ner(m["texto"])
        except Exception:
            continue

        # Deduplicar entidades repetidas dentro del mismo chunk
        vistas = {}
        for ent in entidades:
            texto_ent = ent["word"].strip()
            if len(texto_ent) < MIN_LARGO_ENTIDAD or "#" in texto_ent:
                # "#" indica un sub-token de WordPiece que la agregacion
                # "simple" del pipeline no logro fusionar por completo (ruido).
                continue
            clave = normalizar_entidad(texto_ent)
            if not clave:
                continue
            vistas[clave] = (texto_ent, ent["entity_group"])

        # Nodos
        for clave, (label, tipo) in vistas.items():
            if G.has_node(clave):
                G.nodes[clave]["menciones"] += 1
                fenomenos = set(G.nodes[clave]["fenomenos"].split(";"))
                fenomenos.add(str(m["fenomeno"]))
                G.nodes[clave]["fenomenos"] = ";".join(sorted(fenomenos))
            else:
                G.add_node(clave, label=label, tipo=tipo, menciones=1,
                           fenomenos=str(m["fenomeno"]))

        # Aristas: co-ocurrencia entre todos los pares de entidades del chunk
        claves = sorted(vistas.keys())
        for a in range(len(claves)):
            for b in range(a + 1, len(claves)):
                u, v = claves[a], claves[b]
                if G.has_edge(u, v):
                    G[u][v]["peso"] += 1
                    doc_ids = set(G[u][v]["doc_ids"].split(";"))
                    doc_ids.add(m["doc_id"])
                    G[u][v]["doc_ids"] = ";".join(sorted(doc_ids)[:5])
                else:
                    G.add_edge(u, v, relacion="co_ocurre_con", peso=1,
                               doc_ids=m["doc_id"], chunk_id_evidencia=m["chunk_id"])

        if i % 1000 == 0 or i == len(muestra):
            transcurrido = time.time() - t0
            ritmo = i / transcurrido if transcurrido > 0 else 0
            restante = (len(muestra) - i) / ritmo / 60 if ritmo > 0 else float("nan")
            print(f"  ... NER {i}/{len(muestra)} fragmentos "
                  f"({ritmo:.1f} frag/s, ~{restante:.0f} min restantes) "
                  f"| nodos={G.number_of_nodes()} aristas={G.number_of_edges()}")

    print(f"\nGrafo construido: {G.number_of_nodes()} nodos (entidades), "
          f"{G.number_of_edges()} aristas (relaciones de co-ocurrencia).")

    SALIDA_GRAFO.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(G, SALIDA_GRAFO)
    print(f"Guardado en: {SALIDA_GRAFO}")


if __name__ == "__main__":
    main()
