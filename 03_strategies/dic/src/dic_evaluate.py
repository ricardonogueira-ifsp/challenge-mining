"""Mede o DIC (dicionario uniforme, versao parcial) SO NOS 7.481 DOCUMENTOS DE TREINO. O teste nunca e lido.

Medidas (sem ponderar): mencao por documento e mencao por par documento-padrao. Rotulos: sample.csv (y_consenso) e
consensus_pairs.csv (so os 23 padroes do GoF; Factory e Wrapper ficam fora). Grava data/dic_train_*.csv e
dic_train_ocorrencias.parquet (uma linha por ocorrencia).
Uso: python -X utf8 -I 03_strategies/dic/src/dic_evaluate.py [--dicionario CAMINHO] [--etiqueta v1]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1] / "common"
sys.path[:0] = [str(RAIZ), str(AQUI)]
import analyzer as an  # noqa: E402
import targets as alvos  # noqa: E402
import config  # noqa: E402
from common import textos_do_corpus  # noqa: E402

SAIDA = AQUI.parent / "data"
SAIDA.mkdir(parents=True, exist_ok=True)
PADROES = ["abstract_factory", "builder", "factory_method", "prototype", "singleton", "adapter", "bridge", "composite", "decorator",
           "facade", "flyweight", "proxy", "chain_of_responsibility", "command", "interpreter", "iterator", "mediator", "memento",
           "observer", "state", "strategy", "template_method", "visitor"]


def prf(pred, ver):
    pred, ver = np.asarray(pred, bool), np.asarray(ver, bool)
    tp, fp, fn = int((pred & ver).sum()), int((pred & ~ver).sum()), int((~pred & ver).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if tp else 0.0
    return {"n": len(pred), "positivos": int(ver.sum()), "tp": tp, "fp": fp, "fn": fn, "precisao": round(p, 3), "revocacao": round(r, 3), "f1": round(f, 3)}


def main():
    etq = sys.argv[sys.argv.index("--etiqueta") + 1] if "--etiqueta" in sys.argv else "v1"
    if "--dicionario" in sys.argv:
        an._opts["dicionario"] = Path(sys.argv[sys.argv.index("--dicionario") + 1])
        an._cfg = None
    a = alvos.alvo_da_amostra(pd.read_csv(config.AMOSTRA, encoding="utf-8-sig"))
    tr = a[a["conjunto"] == "treino"].reset_index(drop=True)
    assert len(tr) == 7481 and (tr["conjunto"] == "treino").all()
    pares = alvos.pares_alvo()
    pares = pares[pares["id"].isin(tr["id"])]
    print("treino:", len(tr), "documentos; pares de rotulo (23 padroes):", len(pares), flush=True)
    textos = textos_do_corpus(tr)
    linhas = []
    for k, (i, txt) in enumerate(zip(tr["id"], textos)):
        for o in an.avaliar_documento(txt):
            linhas.append({"id": i, "padrao": o[1], "regra": o[0], "linha": o[4], "secao": o[5], "via": o[11], "trecho": o[6]})
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{len(tr)}", flush=True)
    oc = pd.DataFrame(linhas)
    oc.to_parquet(SAIDA / f"dic_train_{etq}_occurrences.parquet", index=False)
    # par proposto: padrao com ocorrencias no documento
    par = oc.groupby(["id", "padrao"]).agg(n=("linha", "size")).reset_index()
    # --- mencao por documento
    prop_doc = set(par["id"])
    y = tr["y"].to_numpy(bool)
    pred = tr["id"].isin(prop_doc).to_numpy()
    res = [{"nivel": "documento", "medida": "mencao", **prf(pred, y)}]
    # --- mencao por par (universo: pares rotulados + pares propostos)
    rot = set(map(tuple, pares[["id", "padrao"]].to_numpy()))
    prop = set(map(tuple, par[["id", "padrao"]].to_numpy()))
    univ = sorted(rot | prop)
    res.append({"nivel": "par", "medida": "mencao", **prf([u in prop for u in univ], [u in rot for u in univ])})
    r = pd.DataFrame(res)
    r.to_csv(SAIDA / f"dic_train_{etq}_summary.csv", index=False)
    print(r.to_string(index=False))
    # por padrao (mencao por par)
    rows = []
    for g in PADROES:
        u = [x for x in univ if x[1] == g]
        rows.append({"padrao": g, **prf([x in prop for x in u], [x in rot for x in u])})
    pd.DataFrame(rows).to_csv(SAIDA / f"dic_train_{etq}_by_pattern.csv", index=False)
    print(pd.DataFrame(rows)[["padrao", "positivos", "tp", "fp", "fn", "precisao", "revocacao", "f1"]].to_string(index=False))



if __name__ == "__main__":
    main()
