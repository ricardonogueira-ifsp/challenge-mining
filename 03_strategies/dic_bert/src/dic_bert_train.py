"""DIC+BERT: DIC congelado + ModernBERT-base + LoRA, entrada PARCIAL (titulo da secao + linha de cada mencao, ate 4.096 tokens). SO NO TREINO.

Pares do treino em data/train_pairs.parquet (os pares que o DIC propoe nos documentos de treino), mesmo LoRA do BERT (lora.py).
Uma tarefa (mention), 6 adaptadores (completo + dobras 0 a 4, dobras = repositorios): o par menciona o padrao? (1 saida)
Notas fora da dobra escolhem os limiares. O TESTE NUNCA E LIDO. Retomavel. Saidas: models/dic_bert_mention/ e data/dic_bert_mention_oof.parquet.
Uso: python -X utf8 -I 03_strategies/dic_bert/src/dic_bert_train.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1] / "common"   # config.py e modulos compartilhados
sys.path.insert(0, str(RAIZ))
import targets as alvos  # noqa: E402
import config  # noqa: E402
import lora as lora33  # noqa: E402

N_DOBRAS = 5
SAIDA = AQUI.parent / "data"
MODELOS = AQUI.parent / "models"


def main():
    tarefa = "mention"
    a = alvos.alvo_da_amostra(pd.read_csv(config.AMOSTRA, encoding="utf-8-sig"))
    tr = a[a["conjunto"] == "treino"]
    assert len(tr) == 7481 and (tr["conjunto"] == "treino").all()
    pares = pd.read_parquet(SAIDA / "train_pairs.parquet")
    assert pares["id"].isin(tr["id"]).all(), "ha par fora do treino"
    dobras = pd.read_csv(config.DOBRAS, encoding="utf-8-sig").set_index("repo_name")["dobra"]
    pares = pares.merge(tr[["id", "repo_name"]], on="id")
    pares["dobra"] = pares["repo_name"].map(dobras)
    pa = alvos.pares_alvo()
    rot = set(zip(pa["id"], pa["padrao"]))
    Y = np.array([(i, g) in rot for i, g in zip(pares["id"], pares["padrao"])], bool)[:, None]
    usar = np.ones(len(pares), bool)
    pesos = np.array([1.0])
    print(f"[dic_bert {tarefa}] {int(usar.sum())} pares usados, {int(Y[usar, 0].sum())} positivos", flush=True)
    tok = lora33.carregar_tokenizador()
    ids = lora33.tokenizar(tok, pares["texto"].tolist())
    pad = tok.pad_token_id
    repos = pares["repo_name"].to_numpy()
    dob = pares["dobra"].to_numpy()
    base = MODELOS / f"dic_bert_{tarefa}"
    oof = np.full(Y.shape, np.nan)
    trabalhos = [("completo", np.where(usar)[0], None)] + [(f"dobra{k}", np.where(usar & (dob != k))[0], np.where(usar & (dob == k))[0]) for k in range(N_DOBRAS)]
    for nome, d, f in trabalhos:
        pasta = base / nome
        if (pasta / "adapter_model.safetensors").exists() and (f is None or (pasta / "oof.npy").exists()):
            print(f"[dic_bert {tarefa}/{nome}] ja pronto", flush=True)
            if f is not None:
                oof[f] = np.load(pasta / "oof.npy")
            continue
        t0 = time.time()
        print(f"[dic_bert {tarefa}/{nome}] treino com {len(d)} pares", flush=True)
        pasta.mkdir(parents=True, exist_ok=True)
        modelo = lora33.treinar(ids, Y, repos, d, pad, pesos, estado=pasta / "estado.pt")
        pasta.mkdir(parents=True, exist_ok=True)
        modelo.save_pretrained(pasta)
        if f is not None:
            notas = lora33.prever(modelo, ids, f, pad)
            np.save(pasta / "oof.npy", notas)
            oof[f] = notas
        (pasta / "estado.pt").unlink(missing_ok=True)
        print(f"[dic_bert {tarefa}/{nome}] pronto em {(time.time() - t0) / 60:.1f} min", flush=True)
        del modelo
        __import__("torch").cuda.empty_cache()
    if not np.isnan(oof[usar]).any():
        pd.DataFrame({"id": pares["id"], "padrao": pares["padrao"], "usado": usar, "y": Y[:, 0], "nota": oof[:, 0]}).to_parquet(
            SAIDA / f"dic_bert_{tarefa}_oof.parquet", index=False)
        print(f"[dic_bert {tarefa}] notas fora da dobra gravadas", flush=True)


if __name__ == "__main__":
    main()
