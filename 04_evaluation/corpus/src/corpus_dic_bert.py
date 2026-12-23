"""DIC+BERT (congelado) nos pares do corpus gravados por corpus_dic.py. Nada e treinado.

Para cada pairs_XX_YYY.parquet pronto grava dic_bert_XX_YYY.parquet (doc, padrao, nota_mencao), com o adaptador `completo`.
Acompanha a etapa de CPU: espera blocos novos ate existir DONE_CPU. Retomavel. Grava DONE_DIC_BERT no fim.
Uso: python -X utf8 -I 04_evaluation/corpus/src/corpus_dic_bert.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
STRAT = AQUI.parents[2] / "03_strategies"
sys.path[:0] = [str(STRAT / "common"), str(STRAT / "dic" / "src"), str(STRAT / "dic_bert" / "src")]
import corpus_batches as cl  # noqa: E402
import lora as lora33  # noqa: E402

DESTINO = AQUI.parent / "data" / "corpus"
MODELOS = STRAT / "dic_bert" / "models"


def main():
    tok = lora33.carregar_tokenizador()
    modelo = lora33.carregar_adaptador(MODELOS / "dic_bert_mention" / "completo", 1)
    while True:
        acabou = (DESTINO / "DONE_CPU").exists()
        falta = [a for a in sorted(DESTINO.glob("pairs_*.parquet")) if not (DESTINO / a.name.replace("pairs_", "dic_bert_")).exists()]
        if not falta:
            if acabou:
                break
            time.sleep(60)
            continue
        for arq in falta:
            cl.conferir_bateria()
            t0 = time.time()
            p = pd.read_parquet(arq, columns=["doc", "padrao", "texto"])
            r = p[["doc", "padrao"]].copy()
            if len(p):
                ids = lora33.tokenizar(tok, p["texto"].tolist())
                r["nota_mencao"] = lora33.prever(modelo, ids, np.arange(len(p)), tok.pad_token_id)[:, 0]
            else:
                r["nota_mencao"] = []
            cl.gravar(r, DESTINO / arq.name.replace("pairs_", "dic_bert_"))
            print(f"{arq.stem}: {len(p)} pares, {time.time() - t0:.0f} s", flush=True)
    (DESTINO / "DONE_DIC_BERT").write_text("ok")
    print("concluido", flush=True)


if __name__ == "__main__":
    main()
