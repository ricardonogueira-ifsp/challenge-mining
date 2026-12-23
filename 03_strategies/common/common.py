"""Funcoes de apoio usadas por varias etapas (grafico no estilo padrao do matplotlib)."""
import re

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.style.use("default")


def fmt(n, casas=0):
    """Numero com ponto no milhar e virgula decimal. Ex.: 435934 -> '435.934'."""
    texto = f"{n:,.{casas}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


MAX_CHARS_LINHA = 10**9     # linha sem corte 


def limpar_texto(texto):
    """Comentarios HTML e blocos de codigo viram linhas vazias (o numero das linhas nao muda)."""
    t = re.sub(r"<!--.*?-->", lambda m: "\n" * m.group(0).count("\n"), texto, flags=re.S)
    return re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), t, flags=re.S)


def titulo_da_secao(limpas, i):
    """Ultimo cabecalho (linha que comeca com #) entre as linhas 1 e i."""
    for k in range(i, 0, -1):
        s = limpas[k - 1].strip()
        if s.startswith("#"):
            return re.sub(r"[*`]", "", s)      # titulo inteiro (sem corte)
    return ""


def janela(linhas, limpas, i, j):
    """Texto em volta da linha i (conta a partir de 1): titulo da secao + linhas i-j a i+j (cada uma cortada em 600 caracteres).
    j = 0: so a linha. j > 0: a linha alvo recebe o prefixo '>>> '."""
    secao = titulo_da_secao(limpas, i)
    inicio, fim = max(0, i - 1 - j), min(len(linhas), i + j)
    if j == 0:
        corpo = [linhas[i - 1][:MAX_CHARS_LINHA]]
    else:
        corpo = [(">>> " if k == i - 1 else "") + linhas[k][:MAX_CHARS_LINHA] for k in range(inicio, fim)]
    return (secao + "\n" if secao else "") + "\n".join(corpo)


def docs_da_amostra(presenca, amostra):
    """Documentos da amostra (treino e teste) ligados ao numero `doc` do corpus, pelo tipo, repositorio e caminho.
    `presenca` = presenca_docs.parquet (colunas doc, tipo, repo_name, file_path); `amostra` = sample.csv.
    Chaves repetidas no corpus ficam de fora (nao da para saber qual documento e)."""
    chave = presenca.loc[presenca["tipo"].notna(), ["doc", "tipo", "repo_name", "file_path"]]
    chave = chave.drop_duplicates(["tipo", "repo_name", "file_path"], keep=False)
    return amostra.merge(chave, on=["tipo", "repo_name", "file_path"], how="inner")


def textos_do_corpus(docs, corte=None):
    """Texto de cada documento de `docs` (colunas tipo, repo_name, file_path), na mesma ordem, cortado em `corte` caracteres (None = sem corte).
    Busca no corpus (etapa 1) pelo tipo, repositorio e caminho."""
    import duckdb

    import config
    con = duckdb.connect()
    textos = pd.Series(index=docs.index, dtype=object)
    for tipo, x in docs.groupby("tipo"):
        arq, papel = config.TIPOS_BUSCA[tipo]
        con.register("chaves", x[["repo_name", "file_path"]].drop_duplicates())
        filtro = f"and p.spec_role = '{papel}'" if papel else ""
        achados = con.sql(f"select p.repo_name, p.file_path, p.content from '{config.corpus(arq).as_posix()}' p "
                          f"join chaves using (repo_name, file_path) where p.tipo = '{arq}' {filtro}").df()
        achados = achados.drop_duplicates(["repo_name", "file_path"]).set_index(["repo_name", "file_path"])["content"]
        for idx, r in x.iterrows():
            if (r["repo_name"], r["file_path"]) not in achados.index:
                raise SystemExit(f"documento fora do corpus: {r['repo_name']} {r['file_path']}")
            textos[idx] = achados[(r["repo_name"], r["file_path"])][:corte]
    return textos
