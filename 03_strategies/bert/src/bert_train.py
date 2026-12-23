"""BERT: ModernBERT-base + LoRA no documento (texto cortado em 4.096 tokens), SEM dicionario. Treina SO NO TREINO (7.481 documentos).

Uma tarefa (mention), 6 adaptadores (completo + uma por dobra, dobras agrupadas por repositorio):
  mention  24 saidas: menciona algum dos 23 padroes (saida 0) e cada um dos 23 padroes (saidas 1 a 23); perda: 1/2 na saida 0, 1/2 dividido nas 23.
Cada adaptador da dobra k e treinado sem a dobra k e pontua a dobra k (notas fora da dobra, para os limiares). O adaptador `completo` e salvo para
o corpus e para o teste. O TESTE NUNCA E LIDO NEM PONTUADO por este programa. Retomavel: adaptadores prontos sao pulados.
Saidas: models/bert_mention/{completo,dobra0..4}/ e data/bert_mention_oof.parquet.
Uso: python -X utf8 -I 03_strategies/bert/src/bert_train.py [--ensaio]
"""
import os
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
from common import textos_do_corpus  # noqa: E402

N_DOBRAS = 5
SAIDA = AQUI.parent / "data"
MODELOS = AQUI.parent / "models"


def main():
    tarefa = "mention"
    ensaio = "--ensaio" in sys.argv
    if (SAIDA / f"PARAR_T{os.environ.get('TRABALHADOR', '0')}").exists():      # desliga um trabalhador sem parar a fila
        print("trabalhador desligado", flush=True)
        return
    a = alvos.alvo_da_amostra(pd.read_csv(config.AMOSTRA, encoding="utf-8-sig"))
    tr = a[a["conjunto"] == "treino"].reset_index(drop=True)
    assert len(tr) == 7481 and (tr["conjunto"] == "treino").all()
    dobras = pd.read_csv(config.DOBRAS, encoding="utf-8-sig").set_index("repo_name")["dobra"]
    dobra = tr["repo_name"].map(dobras).to_numpy()
    assert not np.isnan(dobra).any()
    pares = alvos.pares_alvo()
    pares = pares[pares["id"].isin(tr["id"])]
    confirmados = set(zip(pares["id"], pares["padrao"]))
    Y = np.column_stack([tr["y"].to_numpy(bool)] + [[(i, g) in confirmados for i in tr["id"]] for g in alvos.PADROES])
    pesos = np.array([0.5] + [0.5 / len(alvos.PADROES)] * len(alvos.PADROES))
    usar = np.ones(len(tr), bool)
    print(f"[{tarefa}] treino: {int(usar.sum())} documentos usados, {int(Y[usar, 0].sum())} positivos na saida 0, {Y.shape[1]} saidas", flush=True)

    tok = lora33.carregar_tokenizador()
    texto = textos_do_corpus(tr)
    ids = lora33.tokenizar(tok, texto.tolist())
    n_tok = np.array([len(x) for x in ids])
    print(f"tokens por documento (ja cortados em {lora33.LIMITE_TOKENS}): mediana {int(np.median(n_tok))}, total {int(n_tok.sum()):,}", flush=True)
    pad = tok.pad_token_id
    repos = tr["repo_name"].to_numpy()
    base = MODELOS / f"bert_{tarefa}"
    oof_arq = SAIDA / f"bert_{tarefa}_oof.parquet"
    oof = np.full(Y.shape, np.nan)
    trabalhos = [("completo", np.where(usar)[0], None)] + [(f"dobra{k}", np.where(usar & (dobra != k))[0], np.where(usar & (dobra == k))[0]) for k in range(N_DOBRAS)]
    trabalhador = os.environ.get("TRABALHADOR", "0")
    for nome, d, f in trabalhos:
        pasta = base / nome
        arq_oof = pasta / "oof.npy"
        if (pasta / "adapter_model.safetensors").exists() and (f is None or arq_oof.exists()):
            print(f"[{tarefa}/{nome}] ja pronto", flush=True)
            if f is not None:
                oof[f] = np.load(arq_oof)
            continue
        pasta.mkdir(parents=True, exist_ok=True)
        if any(pasta.glob(".reserva_*")) and not (pasta / f".reserva_{trabalhador}").exists():
            print(f"[{tarefa}/{nome}] em treino por outro trabalhador", flush=True)
            continue
        (pasta / f".reserva_{trabalhador}").write_text(str(os.getpid()))      # reserva por arquivo (a fila apaga a do trabalhador que cair)
        print(f"[{tarefa}/{nome}] treino com {len(d)} documentos (trabalhador {trabalhador})", flush=True)
        t0 = time.time()
        if ensaio:
            d = d[:48]
            lora33.EPOCAS = 1
        modelo = lora33.treinar(ids, Y, repos, d, pad, pesos, estado=None if ensaio else pasta / "estado.pt")
        if ensaio:
            print(f"ensaio: {time.time() - t0:.0f} s; pico de memoria {__import__('torch').cuda.max_memory_allocated() / 2**30:.2f} GiB; nada salvo", flush=True)
            return
        pasta.mkdir(parents=True, exist_ok=True)
        modelo.save_pretrained(pasta)
        if f is not None:
            notas = lora33.prever(modelo, ids, f, pad)
            np.save(arq_oof, notas)
            oof[f] = notas
        (pasta / "estado.pt").unlink(missing_ok=True)
        (pasta / f".reserva_{trabalhador}").unlink(missing_ok=True)
        print(f"[{tarefa}/{nome}] pronto em {(time.time() - t0) / 3600:.2f} h", flush=True)
        del modelo
        __import__("torch").cuda.empty_cache()
    for nome, d, f in trabalhos:               # carrega as notas dos adaptadores que outros trabalhadores terminaram
        if f is not None and (base / nome / "oof.npy").exists() and np.isnan(oof[f]).any():
            oof[f] = np.load(base / nome / "oof.npy")
    if not np.isnan(oof[usar]).any():
        cols = {f"s{k}": oof[:, k] for k in range(Y.shape[1])}
        pd.DataFrame({"id": tr["id"], "usado": usar, **cols}).to_parquet(oof_arq, index=False)
        print(f"[{tarefa}] notas fora da dobra gravadas: {oof_arq.name}", flush=True)


if __name__ == "__main__":
    main()
