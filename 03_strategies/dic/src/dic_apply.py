"""DIC - presenca de padrao de projeto do GoF em cada documento do corpus, com o dicionario (03_strategies/dic/data/dictionary.yaml).

Um documento tem padrao se alguma regra do dicionario casa em alguma linha. A logica das regras esta em analyzer.py.
Documentos: todos os grupos do corpus (spec.md de cada ferramenta e design.md, proposal.md e tasks.md do OpenSpec).
Saidas (03_strategies/dic/data/):
  presenca_docs.parquet  um documento por linha (com_padrao, n_ocorrencias, padroes, grupos, fora_alt)
  ocorrencias.parquet    uma linha por ocorrencia (numero do documento `doc`, linha, padrao, grupo, forca, via)
Uso (a partir da pasta Trabalho):
  python -I 03_strategies/dic/src/dic_apply.py --testes    testes do dicionario (segundos)
  python -I 03_strategies/dic/src/dic_apply.py             corpus completo, em paralelo
"""
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))              # com python -I a pasta do script nao entra no sys.path
sys.path.insert(0, str(AQUI.parents[1] / "common"))   # config.py
import analyzer as an  # noqa: E402
import config  # noqa: E402

COLUNAS = ["spec_role", "repo_name", "file_path", "content", "own_words"]
# secoes de alternativas descartadas: ocorrencias so ai nao contam em "fora_alt"
ALTERNATIVAS = re.compile(r"alternativ|reject|non-?goals?|out of scope|not in scope|considered", re.I)


def analisar_lote(linhas):
    """Analisa um lote de documentos. Devolve (resumo por documento, ocorrencias)."""
    docs, ocorrencias = [], []
    for i, (arq, papel, repo, caminho, texto, palavras) in enumerate(linhas):
        achadas = an.avaliar_documento(texto)
        for o in achadas:
            ocorrencias.append((i, o[4], o[0], o[1], o[3], o[11]))   # (doc no lote, linha, padrao, grupo, forca, via)
        fora_alt = any(not ALTERNATIVAS.search(o[5]) for o in achadas)
        docs.append((arq, papel, repo, caminho, palavras, len(achadas),
                     "|".join(sorted({o[0] for o in achadas})), "|".join(sorted({o[1] for o in achadas})), fora_alt))
    return docs, ocorrencias


def gerar_lotes(tamanho=1000):
    """Le o corpus de cada arquivo em lotes de 1.000 documentos."""
    for arq in config.ARQUIVOS:
        for lote in config.lotes(arq, tamanho, COLUNAS):
            colunas = [lote.column(c).to_pylist() for c in COLUNAS]
            yield [(arq, *c) for c in zip(*colunas)]


if __name__ == "__main__":
    an.rodar_testes()
    if "--testes" in sys.argv:
        raise SystemExit(0)

    config.DADOS_E1.mkdir(parents=True, exist_ok=True)
    docs, ocorrencias = [], []
    with Pool() as pool:
        for k, (d, o) in enumerate(pool.imap(analisar_lote, gerar_lotes(), chunksize=1)):
            # numero do documento = posicao na ordem do corpus (a chave repo/caminho pode se repetir)
            ocorrencias += [(len(docs) + r[0], *r[1:]) for r in o]
            docs += d
            if k % 40 == 0:
                print(f"{len(docs):,} documentos", flush=True)

    colunas = ["arq", "spec_role", "repo_name", "file_path", "own_words", "n_ocorrencias", "padroes", "grupos", "fora_alt"]
    df = pd.DataFrame(docs, columns=colunas)
    df.insert(0, "doc", range(len(df)))
    df["tipo"] = df["arq"]
    df["tool"] = df["arq"].str.split("/").str[0]
    df["com_padrao"] = df["n_ocorrencias"] > 0
    df["fora_alt"] = df["com_padrao"] & df["fora_alt"]
    oc = pd.DataFrame(ocorrencias, columns=["doc", "linha", "padrao", "grupo", "forca", "via"])
    df = df.sort_values(["arq", "repo_name", "file_path"]).reset_index(drop=True)
    df.to_parquet(config.PRESENCA, index=False)

    assert not oc.duplicated(["doc", "linha", "padrao"]).any(), "par (linha, padrao) repetido"
    oc.to_parquet(config.OCORRENCIAS, index=False)
    print(f"documentos: {len(df):,} | com padrao: {int(df['com_padrao'].sum()):,} | ocorrencias: {len(oc):,}")
