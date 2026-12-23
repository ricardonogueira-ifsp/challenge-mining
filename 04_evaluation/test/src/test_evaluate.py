"""Avaliacao no teste (2.519 documentos) de DIC, BERT e DIC+BERT, so a mencao. SO POR ORDEM DO USUARIO. Nao roda o corpus.

Nada e treinado nem escolhido aqui: modelos `completo` ja salvos, dicionario congelado (conferido por hash) e limiares recalculados das notas FORA
DA DOBRA DO TREINO (os mesmos de bert_thresholds.csv e dic_bert_thresholds.csv, sem arredondamento).

Medidas (sem ponderar; ponderado pelo peso da amostra como complemento):
  mencao_documento  2.519 documentos; alvo = menciona algum dos 23.
  mencao_par        2.519 x 23 pares, A MESMA BASE para as tres abordagens (DIC+BERT so pode aceitar pares propostos pelo DIC).
IC de 95% por bootstrap de repositorios (2.000 reamostras, pareado).

Etapas retomaveis: as notas ficam em data/scores/ e nao sao recalculadas se existirem.
Uso: python -X utf8 -I 04_evaluation/test/src/test_evaluate.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

AQUI = Path(__file__).resolve().parent
STRAT = AQUI.parents[2] / "03_strategies"
sys.path[:0] = [str(STRAT / "common"), str(STRAT / "dic" / "src"), str(STRAT / "dic_bert" / "src")]
import targets as alvos  # noqa: E402
import config  # noqa: E402
import model_input as entrada  # noqa: E402
import pairs as pares33  # noqa: E402
from common import textos_do_corpus  # noqa: E402

warnings.filterwarnings("ignore")
DADOS = AQUI.parent / "data"
SAIDA = DADOS / "scores"
MODELOS = {"bert": STRAT / "bert" / "models", "dic_bert": STRAT / "dic_bert" / "models"}      # adaptadores de cada estrategia
DADOS_BERT = STRAT / "bert" / "data"                 # notas fora da dobra e limiares do BERT
DADOS_DICBERT = STRAT / "dic_bert" / "data"          # idem, do DIC+BERT
B, SEMENTE = 2000, 20261203
N = len(alvos.PADROES)


def amostra():
    a = alvos.alvo_da_amostra(pd.read_csv(config.AMOSTRA, encoding="utf-8-sig"))
    tr = a[a["conjunto"] == "treino"].reset_index(drop=True)
    te = a[a["conjunto"] == "teste"].reset_index(drop=True)
    assert len(tr) == 7481 and len(te) == 2519
    assert not set(tr["repo_name"]) & set(te["repo_name"]), "repositorio nos dois conjuntos"
    return tr, te


def melhor_limiar(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f))])


def limiares(tr):
    """Limiares das notas fora da dobra do treino, conferidos com os CSV gravados."""
    t = {}
    m = pd.read_parquet(DADOS_BERT / "bert_mention_oof.parquet")
    pa = alvos.pares_alvo()
    conf = set(zip(pa["id"], pa["padrao"]))
    Yp = np.array([[(i, g) in conf for g in alvos.PADROES] for i in tr["id"]])
    assert m["id"].tolist() == tr["id"].tolist()
    t["bert_mencao_documento"] = melhor_limiar(tr["y"], m["s0"])
    t["bert_mencao_par"] = melhor_limiar(Yp.ravel(), m[[f"s{k}" for k in range(1, N + 1)]].to_numpy().ravel())
    d = pd.read_parquet(DADOS_DICBERT / "dic_bert_mention_oof.parquet")
    d = d[d["usado"]]
    t["dic_bert_mencao_par"] = melhor_limiar(d["y"], d["nota"])
    gravado = {}
    for c, pasta in (("bert", DADOS_BERT), ("dic_bert", DADOS_DICBERT)):
        d = pd.read_csv(pasta / f"{c}_thresholds.csv")
        gravado.update({f"{c}_{n}": v for n, v in zip(d.iloc[:, 0], d["limiar"])})
    for k, v in t.items():
        assert abs(gravado[k] - v) < 2e-4, f"limiar {k}: {v} difere do gravado {gravado[k]}"
    return t


def notas(te):
    """Calcula (uma vez) as notas de todas as abordagens nos documentos de teste."""
    SAIDA.mkdir(parents=True, exist_ok=True)
    textos = textos_do_corpus(te).tolist()
    arq = SAIDA / "test_pairs.parquet"
    if not arq.exists():
        pares33.montar_pares(te, textos).to_parquet(arq, index=False)          # confere o hash do dicionario
        print("DIC: pares do teste montados", flush=True)
    pares = pd.read_parquet(arq)

    import torch
    import lora as lora33
    tok = lora33.carregar_tokenizador()
    pad_id = tok.pad_token_id
    trabalhos = [("dic_bert", "mention", 1, pares["texto"].tolist()), ("bert", "mention", N + 1, textos)]
    ids = {}
    for abord, tarefa, n_saidas, tx in trabalhos:
        arq = SAIDA / f"test_{abord}_{tarefa}.npy"
        if arq.exists():
            continue
        if abord not in ids:
            ids[abord] = lora33.tokenizar(tok, tx)
        print(f"{abord} {tarefa}: pontuando {len(tx)} entradas", flush=True)
        modelo = lora33.carregar_adaptador(MODELOS[abord] / f"{abord}_{tarefa}" / "completo", n_saidas)
        s = lora33.prever(modelo, ids[abord], np.arange(len(tx)), pad_id)
        np.save(arq, s)
        print(f"{abord} {tarefa}: gravado", flush=True)
        del modelo
        torch.cuda.empty_cache()
    return pares


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return p, r, f


def avaliar(medida, base, preds, y, repos, pesos, linhas, difs):
    """preds: dict abordagem -> vetor booleano na ordem de y. Acrescenta metricas (com IC) e diferencas pareadas de F1."""
    y = np.asarray(y, bool)
    cod, unicos = pd.factorize(repos)
    rng = np.random.default_rng(SEMENTE)
    mult = rng.multinomial(len(unicos), np.full(len(unicos), 1 / len(unicos)), size=B)      # (B, n_repos)
    dist = {}
    for nome, p in preds.items():
        p = np.asarray(p, bool)
        c = [np.bincount(cod, weights=v.astype(float), minlength=len(unicos)) for v in (p & y, p & ~y, ~p & y)]
        tp, fp, fn = (mult @ x for x in c)
        dist[nome] = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(B), where=(2 * tp + fp + fn) > 0)
        pr, rv, f1 = prf((p & y).sum(), (p & ~y).sum(), (~p & y).sum())
        wp, wr, wf = prf(pesos[p & y].sum(), pesos[p & ~y].sum(), pesos[~p & y].sum())
        lo, hi = np.percentile(dist[nome], [2.5, 97.5])
        linhas.append({"medida": medida, "base": base, "abordagem": nome, "n": len(y), "positivos": int(y.sum()), "marcados": int(p.sum()),
                       "precisao": pr, "revocacao": rv, "f1": f1, "f1_ic_inf": lo, "f1_ic_sup": hi,
                       "precisao_pond": wp, "revocacao_pond": wr, "f1_pond": wf})
    nomes = list(preds)
    f1s = {l["abordagem"]: l["f1"] for l in linhas if l["medida"] == medida}
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            lo, hi = np.percentile(dist[b] - dist[a], [2.5, 97.5])
            difs.append({"medida": medida, "comparacao": f"{b} - {a}", "dif_f1": f1s[b] - f1s[a], "ic_inf": lo, "ic_sup": hi})


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)          # em um clone do repositorio as pastas vazias nao existem
    tr, te = amostra()
    lim = limiares(tr)
    pd.Series(lim, name="limiar").rename_axis("decisao").to_csv(SAIDA.parent / "test_thresholds_used.csv")
    pares = notas(te)

    n = len(te)
    pos = {i: k for k, i in enumerate(te["id"])}
    pg = {g: k for k, g in enumerate(alvos.PADROES)}
    pa = alvos.pares_alvo()
    pa = pa[pa["id"].isin(pos)]
    Yp = np.zeros((n, N), bool)
    for i, g in zip(pa["id"], pa["padrao"]):
        Yp[pos[i], pg[g]] = True
    lin = pares["id"].map(pos).to_numpy()
    col = pares["padrao"].map(pg).to_numpy()
    nota_bert = np.load(SAIDA / "test_bert_mention.npy")
    nota_dic_bert = np.load(SAIDA / "test_dic_bert_mention.npy")[:, 0]

    def matriz(valores):
        m = np.zeros((n, N), bool)
        m[lin, col] = valores
        return m

    # por par: aceito (menciona)
    aceito = {"DIC": np.ones(len(pares), bool), "DIC+BERT": nota_dic_bert >= lim["dic_bert_mencao_par"]}
    M = {k: matriz(v) for k, v in aceito.items()}
    M["BERT"] = nota_bert[:, 1:] >= lim["bert_mencao_par"]
    doc = {"DIC": M["DIC"].any(1), "BERT": nota_bert[:, 0] >= lim["bert_mencao_documento"], "DIC+BERT": M["DIC+BERT"].any(1)}
    ordem = ["DIC", "BERT", "DIC+BERT"]

    repos = te["repo_name"].to_numpy()
    peso = te["peso"].to_numpy(float)
    linhas, difs = [], []
    avaliar("mencao_documento", "documentos do teste", {k: doc[k] for k in ordem}, te["y"], repos, peso, linhas, difs)
    avaliar("mencao_par", "documentos x 23", {k: M[k].ravel() for k in ordem}, Yp.ravel(), np.repeat(repos, N), np.repeat(peso, N), linhas, difs)

    # AUC (nota do documento; DIC nao tem nota)
    def maximo(v):
        m = np.zeros((n, N))
        m[lin, col] = v
        return m.max(1)
    auc = {"BERT": nota_bert[:, 0], "DIC+BERT": maximo(nota_dic_bert)}
    aucs = [{"medida": "mencao_documento", "abordagem": k, "auc": roc_auc_score(te["y"], v)} for k, v in auc.items()]

    por = []
    for k in ordem:
        for g, j in pg.items():
            p, y = M[k][:, j], Yp[:, j]
            pr, rv, f1 = prf((p & y).sum(), (p & ~y).sum(), (~p & y).sum())
            por.append({"abordagem": k, "padrao": g, "positivos": int(y.sum()), "marcados": int(p.sum()), "precisao": pr, "revocacao": rv, "f1": f1})

    for nome, d in (("test_metrics", linhas), ("test_differences", difs), ("test_auc", aucs), ("test_by_pattern", por)):
        pd.DataFrame(d).round(4).to_csv(DADOS / f"{nome}.csv", index=False)
    print(pd.DataFrame(linhas).drop(columns="base").round(3).to_string(index=False))
    print(pd.DataFrame(difs).round(3).to_string(index=False))
    print(pd.DataFrame(aucs).round(3).to_string(index=False))
    print("TESTE AVALIADO.", flush=True)


if __name__ == "__main__":
    main()
