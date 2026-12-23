"""BERT (congelado) no corpus completo. Nada e treinado.

Para cada docs_XX_YYY.parquet (mesmos blocos e numeracao `doc` de corpus_dic.py) grava bert_XX_YYY.parquet: nota de mencao do documento e 23 notas por
padrao. Mesma entrada do teste (texto cortado em 4.096 tokens).
Mesmo procedimento do teste (lora33.prever, lotes de 2): o ensaio de lotes por tamanho foi mais lento e foi descartado.
Retomavel. Espera blocos novos ate DONE_CPU. Grava DONE_BERT_<parte> no fim.
Uso: python -X utf8 -I 04_evaluation/corpus/src/corpus_bert.py [parte total_de_partes]  (processos paralelos dividem os blocos)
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
import targets as alvos  # noqa: E402
import config  # noqa: E402
import corpus_batches as cl  # noqa: E402
import lora as lora33  # noqa: E402

DADOS = AQUI.parent / "data"
TESTE = AQUI.parents[1] / "test" / "data"      # limiares e metricas do teste
DESTINO = DADOS / "corpus"
MODELOS = STRAT / "bert" / "models"
ORCAMENTO, MAXIMO = 8192, 32
LOTE_CPU = 5000


def textos_do_bloco(nome):
    """Textos do bloco XX_YYY, lidos do mesmo arquivo e fatia usados pela etapa de CPU."""
    k, j = map(int, nome.split("_"))
    for i, parte in enumerate(config.lotes(config.TIPOS[k], LOTE_CPU, ["repo_name", "file_path", "content"])):
        if i == j:
            return parte.to_pandas()
    raise SystemExit(f"bloco {nome} nao encontrado no corpus")


def main():
    parte, total = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    tok = lora33.carregar_tokenizador()
    mention = lora33.carregar_adaptador(MODELOS / "bert_mention" / "completo", len(alvos.PADROES) + 1)
    while True:
        acabou = (DESTINO / "DONE_CPU").exists()
        prontos = sorted(a for a in DESTINO.glob("docs_*.parquet") if (DESTINO / a.name.replace("docs_", "pairs_")).exists())
        falta = [a for n, a in enumerate(sorted(DESTINO.glob("docs_*.parquet"))) if a in prontos and n % total == parte
                 and not (DESTINO / a.name.replace("docs_", "bert_")).exists()]
        if not falta:
            if acabou:
                break
            time.sleep(60)
            continue
        for arq in falta:
            cl.conferir_bateria()
            t0 = time.time()
            base = pd.read_parquet(arq, columns=["doc", "repo_name", "file_path"])
            d = textos_do_bloco(arq.stem.replace("docs_", ""))
            assert len(d) == len(base) and (d["repo_name"].to_numpy() == base["repo_name"].to_numpy()).all()
            assert (d["file_path"].to_numpy() == base["file_path"].to_numpy()).all()
            ids = lora33.tokenizar(tok, d["content"].fillna("").tolist())
            s = lora33.prever(mention, ids, np.arange(len(ids)), tok.pad_token_id)
            r = {"doc": base["doc"].to_numpy(), "nota_mencao": s[:, 0]}
            r.update({f"nota_{g}": s[:, k + 1].astype(np.float32) for k, g in enumerate(alvos.PADROES)})
            cl.gravar(pd.DataFrame(r), DESTINO / arq.name.replace("docs_", "bert_"))
            print(f"{arq.stem.replace('docs_', 'bert_')}: {len(d)} documentos, {time.time() - t0:.0f} s", flush=True)
    (DESTINO / f"DONE_BERT_{parte}").write_text("ok")
    print("concluido", flush=True)


if __name__ == "__main__":
    main()
