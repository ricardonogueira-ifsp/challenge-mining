"""Limiares e metricas FORA DA DOBRA do BERT e do DIC+BERT (so treino). NAO treina nem altera modelo algum; so le as notas gravadas por
bert_train.py e dic_bert_train.py (bert_mention_oof, dic_bert_mention_oof) e escolhe UM limiar por decisao (maior F1).
O TESTE NAO E LIDO. Programa que falta de arquivo pula o classificador correspondente.

BERT:     mencao_documento (saida 0) e mencao_par (saidas 1 a 23 juntas). Metricas por padrao (limiar unico do par).
DIC+BERT: mencao_par. Documento menciona = algum par aceito.
Saidas: data/{bert,dic_bert}_thresholds.csv, {bert,dic_bert}_by_pattern.csv, {bert,dic_bert}_document_summary.csv (na pasta de cada estrategia).
Uso: python -X utf8 -I 03_strategies/dic_bert/src/thresholds.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1] / "common"   # config.py e modulos compartilhados
sys.path.insert(0, str(RAIZ))
import targets as alvos  # noqa: E402
import config  # noqa: E402

SAIDA = AQUI.parent / "data"                                   # dic_bert/data
SAIDA_BERT = AQUI.parents[1] / "bert" / "data"                  # notas fora da dobra do BERT


def melhor_limiar(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    k = int(np.argmax(f))
    return float(t[k])


def prf(pred, ver):
    pred, ver = np.asarray(pred, bool), np.asarray(ver, bool)
    tp, fp, fn = int((pred & ver).sum()), int((pred & ~ver).sum()), int((~pred & ver).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if tp else 0.0
    return {"n": len(pred), "positivos": int(ver.sum()), "precisao": round(p, 3), "revocacao": round(r, 3), "f1": round(f, 3)}


def decisao(nome, y, s):
    """Escolhe o limiar nas notas fora da dobra e devolve a linha de resultado."""
    t = melhor_limiar(y, s)
    return t, {"decisao": nome, "limiar": round(t, 4), "auc": round(roc_auc_score(y, s), 3), **prf(s >= t, y)}


def treino():
    a = alvos.alvo_da_amostra(pd.read_csv(config.AMOSTRA, encoding="utf-8-sig"))
    tr = a[a["conjunto"] == "treino"].reset_index(drop=True)
    assert len(tr) == 7481 and (tr["conjunto"] == "treino").all()
    return tr


def bert(tr):
    am = SAIDA_BERT / "bert_mention_oof.parquet"
    if not am.exists():
        print("BERT: falta bert_mention_oof.parquet (adaptadores nao terminaram); pulado", flush=True)
        return
    m = pd.read_parquet(am)
    assert m["id"].tolist() == tr["id"].tolist() and m["usado"].all()
    n = len(alvos.PADROES)
    pa = alvos.pares_alvo()
    conf = set(zip(pa[pa["id"].isin(tr["id"])]["id"], pa[pa["id"].isin(tr["id"])]["padrao"]))
    Yp = np.array([[(i, g) in conf for g in alvos.PADROES] for i in tr["id"]])
    sp = m[[f"s{k}" for k in range(1, n + 1)]].to_numpy()
    yd, sd = tr["y"].to_numpy(bool), m["s0"].to_numpy()
    linhas = []
    td, l = decisao("mencao_documento", yd, sd)
    linhas.append(l)
    tp, l = decisao("mencao_par", Yp.ravel(), sp.ravel())
    linhas.append(l)
    por = [{"padrao": g, "auc": round(roc_auc_score(Yp[:, k], sp[:, k]), 3) if 0 < Yp[:, k].sum() < len(tr) else float("nan"), **prf(sp[:, k] >= tp, Yp[:, k])}
           for k, g in enumerate(alvos.PADROES)]
    pd.DataFrame(por).to_csv(SAIDA_BERT / "bert_by_pattern.csv", index=False)
    resumo = [{"nivel": "documento", "medida": "mencao", **prf(sd >= td, yd)}]
    pd.DataFrame(linhas).to_csv(SAIDA_BERT / "bert_thresholds.csv", index=False)
    pd.DataFrame(resumo).to_csv(SAIDA_BERT / "bert_document_summary.csv", index=False)
    print("== BERT (fora da dobra, treino)\n" + pd.DataFrame(linhas).to_string(index=False) + "\n" + pd.DataFrame(resumo).to_string(index=False), flush=True)


def dic_bert(tr):
    am = SAIDA / "dic_bert_mention_oof.parquet"
    if not am.exists():
        print("DIC+BERT: falta dic_bert_mention_oof.parquet; pulado", flush=True)
        return
    m = pd.read_parquet(am)
    ym, sm = m["y"].to_numpy(bool), m["nota"].to_numpy()
    tm, l = decisao("mencao_par", ym, sm)
    linhas = [l]
    pares = pd.read_parquet(SAIDA / "train_pairs.parquet", columns=["id", "padrao"])
    assert (pares["id"].to_numpy() == m["id"].to_numpy()).all() and (pares["padrao"].to_numpy() == m["padrao"].to_numpy()).all()
    pares["nota_mencao"], pares["y"] = sm, ym
    por = [{"padrao": g, "auc": round(roc_auc_score(d["y"], d["nota_mencao"]), 3) if 0 < d["y"].sum() < len(d) else float("nan"),
            **prf(d["nota_mencao"] >= tm, d["y"])} for g, d in pares.groupby("padrao")]
    pd.DataFrame(por).to_csv(SAIDA / "dic_bert_by_pattern.csv", index=False)
    docs = tr[["id", "y"]].copy()
    aceito = pares["nota_mencao"] >= tm
    resumo = [{"nivel": "documento", "medida": "mencao", **prf(docs["id"].isin(pares.loc[aceito, "id"]), docs["y"])}]
    pd.DataFrame(linhas).to_csv(SAIDA / "dic_bert_thresholds.csv", index=False)
    pd.DataFrame(resumo).to_csv(SAIDA / "dic_bert_document_summary.csv", index=False)
    print("== DIC+BERT (fora da dobra, treino)\n" + pd.DataFrame(linhas).to_string(index=False) + "\n" + pd.DataFrame(resumo).to_string(index=False), flush=True)


if __name__ == "__main__":
    t = treino()
    bert(t)
    dic_bert(t)
