"""DIC (congelado) no corpus completo (544.004 documentos). Nada e treinado nem ajustado.

Um bloco por arquivo do corpus e fatia de ate LOTE documentos (retomavel), na ordem de config.TIPOS (a mesma numeracao `doc` do funil):
  docs_XX_YYY.parquet   um documento por linha: doc, tipo, repo_name, file_path
  pairs_XX_YYY.parquet  um par (documento, padrao) proposto pelo DIC: contagens e o texto da entrada parcial (usado depois pelo DIC+BERT)
Saidas em data/corpus/. Grava DONE_CPU no fim. Os limiares sao aplicados depois, na contagem.
Uso: python -X utf8 -I 04_evaluation/corpus/src/corpus_dic.py [--ensaio]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

AQUI = Path(__file__).resolve().parent
STRAT = AQUI.parents[2] / "03_strategies"
sys.path[:0] = [str(STRAT / "common"), str(STRAT / "dic" / "src"), str(STRAT / "dic_bert" / "src")]
import analyzer as an  # noqa: E402
import config  # noqa: E402
import corpus_batches as cl  # noqa: E402
import pairs as pares33  # noqa: E402

LOTE = 5000
PROCESSOS = 6
TOTAL = 544004


def bloco(docs, destino, nome):
    textos = docs["content"].tolist()
    colunas = {"doc": docs["id"].to_numpy(), "tipo": docs["tipo"].to_numpy(), "repo_name": docs["repo_name"].to_numpy(),
               "file_path": docs["file_path"].to_numpy()}
    cl.gravar(pd.DataFrame(colunas), destino / f"docs_{nome}.parquet")
    try:
        pares = pares33.montar_pares(docs[["id"]], textos, processos=PROCESSOS)
    except KeyError:            # nenhum par proposto no bloco
        pares = pd.DataFrame(columns=["id", "padrao", "n_linhas", "n_ocorr", "texto", "n_tokens"])
    cl.gravar(pares.rename(columns={"id": "doc"}), destino / f"pairs_{nome}.parquet")        # gravado por ultimo: marca o bloco como pronto
    return len(pares)


def main():
    ensaio = "--ensaio" in sys.argv
    destino = AQUI.parent / "data" / ("corpus_ensaio" if ensaio else "corpus")
    destino.mkdir(parents=True, exist_ok=True)
    an.rodar_testes()
    pares33.conferir_dicionario()
    n = 0
    for k, tipo in enumerate(config.TIPOS):
        for j, parte in enumerate(config.lotes(tipo, 500 if ensaio else LOTE, ["repo_name", "file_path", "content"])):
            nome = f"{k:02d}_{j:03d}"
            inicio, n = n, n + parte.num_rows
            if (destino / f"pairs_{nome}.parquet").exists() and not ensaio:
                continue
            cl.conferir_bateria()
            t0 = time.time()
            d = parte.to_pandas()
            d["id"], d["tipo"] = np.arange(inicio, n), tipo
            d["content"] = d["content"].fillna("")
            pares = bloco(d, destino, nome)
            print(f"bloco {nome} ({tipo}): {len(d)} documentos, {pares} pares, {time.time() - t0:.0f} s; total {n:,}", flush=True)
            if ensaio:
                return
    assert n == TOTAL, f"corpus com {n} documentos, esperado {TOTAL}"
    (destino / "DONE_CPU").write_text(str(n))
    print("concluido", flush=True)


if __name__ == "__main__":
    main()
