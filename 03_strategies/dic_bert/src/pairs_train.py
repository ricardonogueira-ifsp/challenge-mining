"""Pares (documento, padrao) que o DIC propoe nos 7.481 documentos de TREINO, com a entrada parcial do DIC+BERT. O teste nunca e lido.

Grava data/train_pairs.parquet, que dic_bert_train.py e thresholds.py leem. Roda o DIC (congelado, conferido por hash) uma vez; nao treina nada.
Uso: python -X utf8 -I 03_strategies/dic_bert/src/pairs_train.py
"""
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]                       # 03_strategies/
sys.path[:0] = [str(RAIZ / "common"), str(RAIZ / "dic" / "src"), str(AQUI)]
import targets as alvos  # noqa: E402
import config  # noqa: E402
import pairs as pares33  # noqa: E402
from common import textos_do_corpus  # noqa: E402

SAIDA = AQUI.parent / "data"


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    a = alvos.alvo_da_amostra(pd.read_csv(config.AMOSTRA, encoding="utf-8-sig"))
    tr = a[a["conjunto"] == "treino"].reset_index(drop=True)
    assert len(tr) == 7481 and (tr["conjunto"] == "treino").all()
    arq = SAIDA / "train_pairs.parquet"
    if arq.exists():
        print(f"ja existe: {arq.name}", flush=True)
        return
    pares = pares33.montar_pares(tr, textos_do_corpus(tr).tolist())            # confere o hash do dicionario
    pares.to_parquet(arq, index=False)
    print(f"pares propostos pelo DIC no treino: {len(pares):,}; truncados em 4.096 tokens: {int((pares['n_tokens'] > 4096).sum())}", flush=True)


if __name__ == "__main__":
    main()
