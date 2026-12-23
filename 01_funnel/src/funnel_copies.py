"""Fase 37 - funil: remove do corpus por grupo (funnel_main.py) as copias identicas (content_sha) tambem ENTRE grupos.

Depois remove as QUASE-identicas entre grupos (mesmo texto sem digitos, espacos e caixa; mesma regra do funil por grupo).
Entre copias, fica a que esta na amostra rotulada; senao a que tem de 50 a 3.000 palavras proprias; depois a ordem de config.TIPOS, repositorio e caminho.
Nenhum documento sai por tamanho: o tamanho so decide qual copia fica (assim os elegiveis coincidem com a populacao dos pesos da amostra).
Os parquets de entrada (funil por grupo) sao so lidos. Saidas em 01_funnel/data/: funnel/part_*.parquet e funnel.csv.
Uso: python -I 01_funnel/src/funnel_copies.py
"""
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))        # config.py fica ao lado deste script
import config  # noqa: E402  (lista e ordem dos grupos)

# corpus de entrada: a saida do funil por grupo (funnel_main.py)
ENTRADA = config.FUNIL_GRUPO / "corpus"


def entrada(tipo):
    return ENTRADA / f"{config.ARQUIVOS[tipo]}.parquet"


SAIDA = AQUI.parent / "data"
SAIDA.mkdir(parents=True, exist_ok=True)
PARTES = config.FUNIL_PARTES     # corpus final: partes part_000.parquet... na ordem de config.TIPOS, com a coluna `tipo`
LINHAS_GRUPO = 5000              # linhas por grupo de linhas (multiplo dos lotes de leitura 500, 1.000 e 5.000); um grupo nunca mistura tipos
LIMITE_PARTE = 60 * 2**20        # troca de parte ao passar de 60 MiB: cada parte fica abaixo de 100 MB, o limite de arquivo do GitHub
PARTES.mkdir(parents=True, exist_ok=True)
for antiga in PARTES.glob("part_*.parquet"):      # refaz o corpus: as partes de uma execucao anterior saem
    antiga.unlink()

def norm(texto):
    return hashlib.md5(re.sub(r"\s+", "", re.sub(r"\d+", "", texto.lower())).encode()).hexdigest()


amostra = pd.read_csv(config.AMOSTRA, encoding="utf-8-sig")
na_amostra = set(zip(amostra["tipo"], amostra["repo_name"], amostra["file_path"]))
chaves = []
for ordem, tipo in enumerate(config.TIPOS):
    df = pq.read_table(entrada(tipo), columns=["repo_name", "file_path", "content_sha", "own_words"]).to_pandas()
    df["tipo"], df["ordem"], df["linha"] = tipo, ordem, range(len(df))
    df["norm"] = [norm(x) for lote in pq.ParquetFile(entrada(tipo)).iter_batches(2000, columns=["content"]) for x in lote.column(0).to_pylist()]
    chaves.append(df)
chaves = pd.concat(chaves, ignore_index=True)
chaves["fora"] = ~chaves["own_words"].between(50, 3000)
chaves["fora_amostra"] = [k not in na_amostra for k in zip(chaves["tipo"], chaves["repo_name"], chaves["file_path"])]
ordenado = chaves.sort_values(["fora_amostra", "fora", "ordem", "repo_name", "file_path", "linha"])
sem_identicas = ordenado.drop_duplicates("content_sha")
unicos = sem_identicas.drop_duplicates("norm")
assert int((~unicos["fora_amostra"]).sum()) == len(amostra), "documento da amostra removido"
print(f"identicas removidas: {len(chaves) - len(sem_identicas):,} | quase-identicas removidas: {len(sem_identicas) - len(unicos):,}")

# esquema comum: colunas na ordem do primeiro grupo e, em cada uma, o primeiro tipo que nao seja `null` (alguns grupos tem colunas vazias)
campos = {}
for tipo in config.TIPOS:
    for campo in pq.ParquetFile(entrada(tipo)).schema_arrow:
        if campo.name not in campos or pa.types.is_null(campos[campo.name]):
            campos[campo.name] = campo.type
esquema = pa.schema([("tipo", pa.string())] + list(campos.items()))

funil = []
escritor = sink = None
n_parte = 0
for tipo in config.TIPOS:
    origem = entrada(tipo)
    manter = sorted(unicos.loc[unicos["tipo"] == tipo, "linha"])
    tabela = pq.read_table(origem).take(pa.array(manter, pa.int64()))
    tabela = tabela.add_column(0, "tipo", pa.array([tipo] * len(tabela), pa.string()))
    tabela = tabela.select(esquema.names).cast(esquema)
    for inicio in range(0, len(tabela), LINHAS_GRUPO):
        if escritor is None:
            sink = pa.OSFile(str(PARTES / f"part_{n_parte:03d}.parquet"), "wb")
            escritor = pq.ParquetWriter(sink, esquema, compression="zstd")
            n_parte += 1
        escritor.write_table(tabela.slice(inicio, LINHAS_GRUPO), row_group_size=LINHAS_GRUPO)
        if sink.tell() >= LIMITE_PARTE:
            escritor.close()
            sink.close()
            escritor = sink = None
    antes = int((chaves["tipo"] == tipo).sum())
    funil.append({"grupo": tipo, "antes": antes, "removidos": antes - len(manter), "depois": len(manter)})

if escritor is not None:
    escritor.close()
    sink.close()
funil = pd.DataFrame(funil)
funil.to_csv(SAIDA / "funnel.csv", index=False)

# conferencia: le o que foi gravado
gravado = pq.read_table(PARTES, columns=["tipo", "content_sha"]).to_pandas()
assert len(gravado) == len(unicos) == gravado["content_sha"].nunique()
assert list(pd.unique(gravado["tipo"])) == config.TIPOS, "ordem dos grupos"
print(funil[funil["removidos"] > 0].to_string(index=False))
tamanhos = [f.stat().st_size for f in PARTES.glob("part_*.parquet")]
assert max(tamanhos) < 95e6, f"parte acima do limite: {max(tamanhos) / 1e6:.0f} MB"
print(f"{len(tamanhos)} partes, a maior com {max(tamanhos) / 1e6:.0f} MB")
print(f"antes {funil['antes'].sum():,} | removidos {funil['removidos'].sum():,} | depois {len(gravado):,}")
