"""Contagens no corpus completo (544.004) a partir das notas gravadas por corpus_dic, corpus_dic_bert e corpus_bert. Nenhum modelo roda.
Limiares do treino (test/data/test_thresholds_used.csv). O BERT entra sozinho quando todos os blocos dele existirem.

Regras (as do teste): documento menciona = algum par aceito (DIC, DIC+BERT) ou nota do documento >= limiar (BERT). Par: DIC proposto;
DIC+BERT aceito; BERT nota do padrao >= limiar. Sem teto por repositorio: a coluna `repositorios` mostra a concentracao.
Saidas: data/corpus_*.csv e data/figures/corpus_*.png.
Uso: python -X utf8 -I 04_evaluation/corpus/src/corpus_counts.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
STRAT = AQUI.parents[2] / "03_strategies"
sys.path[:0] = [str(STRAT / "common"), str(STRAT / "dic" / "src"), str(STRAT / "dic_bert" / "src")]
import targets as alvos  # noqa: E402

DADOS = AQUI.parent / "data"
TESTE = AQUI.parents[1] / "test" / "data"      # limiares e metricas do teste
CORPUS = DADOS / "corpus"
GRAF = AQUI.parent / "data" / "figures"
TOTAL = 544004


def ler(prefixo, colunas=None):
    return pd.concat([pd.read_parquet(a, columns=colunas) for a in sorted(CORPUS.glob(f"{prefixo}_*.parquet"))], ignore_index=True)


def main():
    lim = pd.read_csv(TESTE / "test_thresholds_used.csv").set_index("decisao")["limiar"]
    docs = ler("docs")
    assert len(docs) == TOTAL and (docs["doc"].to_numpy() == np.arange(TOTAL)).all()
    pares = ler("pairs", ["doc", "padrao"])
    dic_bert = ler("dic_bert")
    assert len(dic_bert) == len(pares) and (dic_bert["doc"].to_numpy() == pares["doc"].to_numpy()).all() and (dic_bert["padrao"].to_numpy() == pares["padrao"].to_numpy()).all()
    tem_bert = len(list(CORPUS.glob("bert_*.parquet"))) == len(list(CORPUS.glob("docs_*.parquet")))
    abordagens = ["DIC"] + (["BERT"] if tem_bert else []) + ["DIC+BERT"]

    aceito = {"DIC": np.ones(len(pares), bool), "DIC+BERT": (dic_bert["nota_mencao"] >= lim["dic_bert_mencao_par"]).to_numpy()}
    docp = pares["doc"].to_numpy().astype(np.int64)
    menciona, por_par = {}, {}
    for a in ("DIC", "DIC+BERT"):
        m = np.zeros(TOTAL, bool)
        m[docp[aceito[a]]] = True
        menciona[a] = m
        por_par[a] = pd.DataFrame({"doc": docp[aceito[a]], "padrao": pares["padrao"].to_numpy()[aceito[a]]})
    if tem_bert:
        d = ler("bert")
        assert (d["doc"].to_numpy() == np.arange(TOTAL)).all()
        menciona["BERT"] = (d["nota_mencao"] >= lim["bert_mencao_documento"]).to_numpy()
        linhas, colunas = np.nonzero(d[[f"nota_{g}" for g in alvos.PADROES]].to_numpy() >= lim["bert_mencao_par"])
        por_par["BERT"] = pd.DataFrame({"doc": linhas, "padrao": np.array(alvos.PADROES)[colunas]})

    repo = pd.factorize(docs["repo_name"])[0]
    met = pd.read_csv(TESTE / "test_metrics.csv").set_index(["medida", "abordagem"])

    def resumo(mascara):
        n = int(mascara.sum())
        saida = []
        for a in abordagens:
            m = menciona[a] & mascara
            saida.append({"abordagem": a, "documentos": n, "mencionam": int(m.sum()), "pct_mencionam": 100 * m.sum() / n, "repositorios": len(np.unique(repo[m]))})
        return saida

    total = pd.DataFrame(resumo(np.ones(TOTAL, bool)))
    total["pares_mencao"] = [len(por_par[a]) for a in abordagens]
    for col, medida, chave in (("precisao_teste_mencao", "mencao_documento", "precisao"), ("precisao_pond_teste_mencao", "mencao_documento", "precisao_pond")):
        total[col] = [met.loc[(medida, a), chave] for a in abordagens]
    total.round(3).to_csv(DADOS / "corpus_total.csv", index=False)

    tipo = docs["tipo"].to_numpy()
    ferramenta = np.array([t.split("/")[0] for t in tipo])
    arq = []
    for t in pd.unique(tipo):
        arq += [{"tipo": t, **l} for l in resumo(tipo == t)]
    pd.DataFrame(arq).round(3).to_csv(DADOS / "corpus_by_type.csv", index=False)
    fer = []
    for f in pd.unique(ferramenta):
        fer += [{"ferramenta": f, **l} for l in resumo((ferramenta == f) & np.char.endswith(tipo.astype(str), "/spec.md"))]
    pd.DataFrame(fer).round(3).to_csv(DADOS / "corpus_by_tool_specmd.csv", index=False)
    pad = []
    for a in abordagens:
        n = por_par[a].groupby("padrao").size()
        pad += [{"abordagem": a, "padrao": p, "documentos": int(n.get(p, 0))} for p in alvos.PADROES]
    pad = pd.DataFrame(pad)
    pad.to_csv(DADOS / "corpus_by_pattern.csv", index=False)

    GRAF.mkdir(parents=True, exist_ok=True)
    plt.style.use("default")

    def fim(fig, nome):
        fig.tight_layout()
        fig.savefig(GRAF / nome, dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    b = ax.bar(total["abordagem"], total["pct_mencionam"])
    ax.bar_label(b, fmt="%.1f%%")
    ax.set(xlabel="Approach", ylabel="Documents mentioning a pattern (% of corpus)", ylim=(0, total["pct_mencionam"].max() * 1.15))
    fim(fig, "corpus_01_total.png")

    def barras(tabela, chave, categorias, eixo, nome, largura, formato="%.1f"):
        fig, ax = plt.subplots(figsize=(largura, 5))
        x, w = np.arange(len(categorias)), 0.8 / len(abordagens)
        for j, a in enumerate(abordagens):
            v = tabela[tabela["abordagem"] == a].set_index(chave).reindex(categorias)
            b = ax.bar(x + (j - (len(abordagens) - 1) / 2) * w, v[eixo[0]], w, label=a)
            ax.bar_label(b, fmt=formato, fontsize=6.5, rotation=90, padding=2)
        ax.set_xticks(x, categorias, rotation=30, ha="right")
        ax.set(xlabel={"ferramenta": "Tool", "tipo": "File", "padrao": "Pattern"}[chave], ylabel=eixo[1])
        ax.margins(y=0.15)
        ax.legend(ncol=len(abordagens))
        fim(fig, nome)

    ft = pd.DataFrame(fer)
    cats = ft.drop_duplicates("ferramenta").sort_values("documentos", ascending=False).head(10)["ferramenta"].tolist()
    barras(ft, "ferramenta", cats, ("pct_mencionam", "spec.md files mentioning a pattern (%)"), "corpus_02_tools.png", 13)
    ta = pd.DataFrame(arq)
    cats = [f"openspec/{n}" for n in ("spec.md", "design.md", "proposal.md", "tasks.md")]
    barras(ta, "tipo", cats, ("pct_mencionam", "Documents mentioning a pattern (%)"), "corpus_03_openspec.png", 10)
    cats = pad[pad["abordagem"] == "DIC+BERT"].sort_values("documentos", ascending=False).head(10)["padrao"].tolist()
    barras(pad, "padrao", cats, ("documentos", "Documents"), "corpus_04_patterns.png", 13, "%.0f")

    pd.set_option("display.width", 250)
    print(total.round(2).T.to_string())
    print(ta[ta["tipo"].isin([f"openspec/{n}" for n in ("spec.md", "design.md", "proposal.md", "tasks.md")] + ["speckit/spec.md"])]
          .pivot(index="tipo", columns="abordagem", values="pct_mencionam").round(2).to_string())
    print(pad.pivot(index="padrao", columns="abordagem", values="documentos").sort_values("DIC+BERT", ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
