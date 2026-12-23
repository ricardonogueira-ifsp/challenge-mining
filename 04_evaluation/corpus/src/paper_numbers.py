"""Numeros do artigo para o corpus (Tabelas III a V e Discussao), so a partir das notas gravadas. Nenhum modelo roda.
Unidade: par documento-padrao aceito; um documento menciona quando tem ao menos um par.
Recortes: spec.md de TODAS as ferramentas, juntos, e os arquivos design, proposal e tasks do OpenSpec.
Uso (na pasta Trabalho): python -X utf8 -I 04_evaluation/corpus/src/paper_numbers.py
"""
import glob
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
STRAT = AQUI.parents[2] / "03_strategies"
sys.path[:0] = [str(AQUI), str(AQUI.parents[1] / "test" / "src")] + [str(STRAT / "common"), str(STRAT / "dic" / "src"), str(STRAT / "dic_bert" / "src")]
t = importlib.import_module("test_evaluate")
alvos, D = t.alvos, AQUI.parent / "data"      # D = dados do corpus; os limiares do teste vem de t.DADOS (test/data)
SPEC = "spec.md (todas)"
CATS = [SPEC, "openspec/design.md", "openspec/proposal.md", "openspec/tasks.md"]
CRIACAO = ["abstract_factory", "builder", "factory_method", "prototype", "singleton"]
ESTRUTURA = ["adapter", "bridge", "composite", "decorator", "facade", "flyweight", "proxy"]


def ler(prefixo, colunas=None):
    return pd.concat([pd.read_parquet(a, columns=colunas) for a in sorted(glob.glob(str(D / "corpus" / f"{prefixo}_*.parquet")))], ignore_index=True)


def main():
    docs = ler("docs", ["tipo", "repo_name"])
    p = ler("pairs", ["doc", "padrao"])
    dic_bert = ler("dic_bert")
    lim = pd.read_csv(t.DADOS / "test_thresholds_used.csv").set_index("decisao")["limiar"]
    d, pad = p["doc"].to_numpy().astype(np.int64), p["padrao"].to_numpy()
    P = {"DIC": (d, pad)}
    ok = (dic_bert["nota_mencao"] >= lim["dic_bert_mencao_par"]).to_numpy()
    P["DIC+BERT"] = (d[ok], pad[ok])

    tipo = docs["tipo"].to_numpy()
    grupo = np.where(pd.Series(tipo).str.endswith("/spec.md"), SPEC, tipo)
    assert np.isin(grupo, CATS).all()
    rep = docs["repo_name"].to_numpy()
    linhas = []
    for k in ("DIC", "DIC+BERT"):
        doc, padrao = P[k]
        m = np.zeros(len(docs), bool)
        m[doc] = True
        for g in CATS + ["total"]:
            f = np.ones(len(docs), bool) if g == "total" else grupo == g
            fp = f[doc]
            linhas.append({"abordagem": k, "recorte": g, "pct_documentos": 100 * m[f].mean(),
                           "pct_repositorios": 100 * len(set(rep[f & m])) / len(set(rep[f])), "pairs": int(fp.sum())})
        for nome, v in (("todos", padrao), ("sem_singleton", padrao[padrao != "singleton"])):
            print(k, nome, len(v), f"criacao {100 * np.isin(v, CRIACAO).mean():.1f} estrutura {100 * np.isin(v, ESTRUTURA).mean():.1f} "
                  f"comportamento {100 * (~np.isin(v, CRIACAO + ESTRUTURA)).mean():.1f}")
        vc = pd.Series(rep[np.unique(doc)]).value_counts()
        print(k, f"singleton {100 * (padrao == 'singleton').mean():.1f}; concentracao: 10 repos {100 * vc.head(10).sum() / vc.sum():.1f}%, "
                 f"1% dos repos {100 * vc.head(max(1, len(vc) // 100)).sum() / vc.sum():.1f}%")
    r = pd.DataFrame(linhas).round(3)
    r.to_csv(D / "corpus_paper_numbers.csv", index=False)
    print(r.to_string(index=False))



if __name__ == "__main__":
    main()
