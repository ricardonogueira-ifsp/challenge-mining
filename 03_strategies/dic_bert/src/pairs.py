"""Pares (documento, padrao) propostos pelo DIC congelado e a ENTRADA PARCIAL do DIC+BERT.

Entrada de um par: para CADA linha em que o dicionario marca o padrao no documento (sem teto de linhas), o titulo da secao (inteiro) e a linha
(inteira), juntados em ordem; sem o nome do padrao a parte, sem regras, sem pesos e sem sinais de exclusao. O texto e cortado em 4.096 tokens
(model_input.py), o mesmo corte do BERT e do DIC+BERT. Modulo separado para que os processos filhos (Windows) importem `analisar`.
"""
import hashlib
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]      # 03_strategies/
for p in (RAIZ / "common", RAIZ / "dic" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import analyzer as an  # noqa: E402
import model_input as entrada  # noqa: E402
from common import janela, limpar_texto  # noqa: E402

CONGELADO = RAIZ / "dic" / "data"


def conferir_dicionario():
    """O dicionario em uso tem de ser identico ao congelado (hashes em dictionary_frozen.sha256)."""
    esperado = {l.split()[1].lstrip("*"): l.split()[0] for l in (CONGELADO / "dictionary_frozen.sha256").read_text().splitlines() if l.strip()}
    atual = {"dictionary_frozen.yaml": RAIZ / "dic" / "data" / "dictionary.yaml",
             "analyzer_frozen.py": RAIZ / "dic" / "src" / "analyzer.py",
             "text_window_frozen.py": RAIZ / "dic" / "src" / "text_window.py"}
    for nome, caminho in atual.items():
        h = hashlib.sha256(caminho.read_bytes()).hexdigest()
        assert h == esperado[nome], f"{nome} difere do congelado"


def analisar(texto):
    """Ocorrencias do DIC: (linha, padrao)."""
    return [(o[4], o[1]) for o in an.avaliar_documento(texto)]


def montar_pares(docs, textos, processos=3):
    """docs: DataFrame (id, repo_name, ...); textos: lista de textos na mesma ordem. Devolve um DataFrame com um par por linha:
    id, padrao, n_linhas, n_ocorr, texto (entrada parcial, ja cortada), n_tokens (antes do corte)."""
    conferir_dicionario()
    with Pool(processos) as pool:
        res = pool.map(analisar, list(textos), chunksize=40)
    linhas = []
    for k, (i, r) in enumerate(zip(docs["id"], res)):
        if not r:
            continue
        limpas = limpar_texto(textos[k]).split("\n")
        por_padrao = {}
        for ln, g in r:
            por_padrao.setdefault(g, []).append(ln)
        for g, oc in por_padrao.items():
            ls = sorted(set(oc))
            texto = "\n".join(janela(limpas, limpas, n, 0) for n in ls)
            linhas.append({"id": i, "padrao": g, "n_linhas": len(ls), "n_ocorr": len(oc), "texto_bruto": texto})
    pares = pd.DataFrame(linhas)
    cortados, n_tok = entrada.cortar(pares["texto_bruto"].tolist())
    pares["texto"] = cortados
    pares["n_tokens"] = n_tok
    return pares.drop(columns="texto_bruto")
