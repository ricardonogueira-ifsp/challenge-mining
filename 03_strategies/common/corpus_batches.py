"""Funcoes comuns da aplicacao das abordagens no corpus completo (BERT, E3 e P3): leitura em lotes, gravacao segura e bateria."""
import ctypes
import sys

import pandas as pd
import pyarrow.parquet as pq

import config

CORTE_CARACTERES = 16000
MINIMO_BATERIA = 30


def lotes_do_corpus(presenca, quer, tamanho):
    """Gera (numeros dos documentos, textos cortados) na ordem do corpus, so dos documentos em `quer` (conjunto de `doc`).
    Os lotes sao sempre os mesmos para o mesmo `quer`, o que permite retomar. Confere que a numeracao e a de presenca_docs."""
    repo, caminho = presenca["repo_name"].to_numpy(), presenca["file_path"].to_numpy()
    numeros, textos, n = [], [], 0
    for arq in config.ARQUIVOS:
        for parte in config.lotes(arq, 1000, ["repo_name", "file_path", "content"]):
            r, c = parte.column(0).to_pylist(), parte.column(1).to_pylist()
            assert r[0] == repo[n] and c[-1] == caminho[n + len(c) - 1], "numeracao do corpus difere da de presenca_docs"
            aqui = [k for k in range(parte.num_rows) if n + k in quer]
            if aqui:
                for k, texto in zip(aqui, parte.column(2).take(aqui).to_pylist()):
                    numeros.append(n + k)
                    textos.append(texto[:CORTE_CARACTERES])
                    if len(numeros) == tamanho:
                        yield numeros, textos
                        numeros, textos = [], []
            n += parte.num_rows
    assert n == len(presenca)
    if numeros:
        yield numeros, textos


def ler_presenca():
    p = pd.read_parquet(config.PRESENCA, columns=["doc", "tipo", "repo_name", "file_path"]).sort_values("doc").reset_index(drop=True)
    assert (p["doc"].to_numpy() == p.index.to_numpy()).all()
    return p


def gravar(tabela, caminho):
    """Grava num arquivo temporario e renomeia: uma queda de energia nao deixa parquet pela metade."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_suffix(".tmp")
    tabela.to_parquet(temporario, index=False)
    temporario.replace(caminho)


def conferir_bateria(minimo=MINIMO_BATERIA):
    """Para entre um lote e outro se o notebook estiver na bateria com pouca carga (Windows; o que ja foi salvo fica)."""
    if sys.platform != "win32":
        return

    class Energia(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ubyte) for n in ("tomada", "estado", "carga", "reserva")] + [("vida", ctypes.c_ulong),
                                                                                              ("total", ctypes.c_ulong)]
    e = Energia()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(e))
    if e.tomada == 0 and e.carga < minimo:
        sys.exit(f"parado com {e.carga}% de bateria: ligue na tomada e rode o mesmo comando (retoma do que foi salvo)")
