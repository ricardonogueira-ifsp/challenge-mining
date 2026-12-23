"""Etapa 1 - funil: monta o corpus em ingles de todas as ferramentas do SpecMine.

Para cada grupo (ferramenta x tipo de arquivo) os passos sao:
  bruto -> conteudo nao vazio -> sem copia exata -> sem quase-copia -> idioma = ingles
  -> sem idioma misto
Sem corte por tamanho . A coluna own_words (palavras fora do texto padrao de modelo)
continua gravada.

Grupos:
  - <ferramenta>/spec.md (config.FERRAMENTAS): texto vem de specs.jsonl.gz; idioma vem de spec_content_features.lang
  - openspec/design.md, proposal.md e tasks.md: vem de openspec_artifact_files; idioma detectado aqui (lingua)

Saidas (em 01_funnel/data/by_group/): corpus/<ferramenta>_<tipo>.parquet, funnel.csv,
linhas_padrao_*.txt, idiomas_*.csv, descartados_misto_*.csv e o cache bruto_specs.parquet (cerca de 1 GB).

Uso, a partir da pasta do repositorio (leva dezenas de minutos):
  python -I 01_funnel/src/funnel_main.py
"""
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))        # com python -I a pasta do script nao entra no sys.path
import config  # noqa: E402
from mixed_language import eh_misto, medir  # noqa: E402

SAIDA = config.FUNIL_GRUPO
PARTES = SAIDA / "corpus"
BRUTO = SAIDA / "bruto_specs.parquet"
SPECMINE = config.SPECMINE.as_posix() + "/"
DADOS = config.SPECMINE_DADOS.as_posix() + "/"

FRACAO_PADRAO = 0.01   # linha presente em >= 1% dos documentos do grupo e texto padrao

SAIDA.mkdir(parents=True, exist_ok=True)
PARTES.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
funil = []   # uma linha por (grupo, passo)


def hash_normalizado(texto):
    """Hash do texto sem digitos nem espacos (para achar quase-copias)."""
    texto = re.sub(r"\d+", "", texto.lower())
    texto = re.sub(r"\s+", "", texto)
    return hashlib.md5(texto.encode()).hexdigest()


def linhas_de_texto(texto):
    """Linhas de texto corrido: sem blocos de codigo, titulos, tabelas nem marcadores."""
    texto = re.sub(r"```.*?```", " ", texto, flags=re.S)
    saida = []
    for linha in texto.splitlines():
        s = linha.strip()
        if not s or s.startswith("#") or re.fullmatch(r"[-*_=|\s:]+", s):
            continue
        s = re.sub(r"^[-*+>\d.)\s\[\]xX]+", "", s)
        s = re.sub(r"[*_`]", "", s).strip()
        if s:
            saida.append(s)
    return saida


_detector = None


def detectar_idioma(texto):
    """Idioma com o lingua (13 idiomas candidatos). Roda em processos separados."""
    global _detector
    if _detector is None:
        from lingua import Language, LanguageDetectorBuilder
        L = Language
        _detector = LanguageDetectorBuilder.from_languages(
            L.ENGLISH, L.SPANISH, L.PORTUGUESE, L.GERMAN, L.FRENCH, L.CHINESE, L.JAPANESE, L.KOREAN,
            L.RUSSIAN, L.VIETNAMESE, L.ITALIAN, L.TURKISH, L.INDONESIAN).build()
    if not texto.strip():
        return "unknown"
    idioma = _detector.detect_language_of(texto)
    return idioma.iso_code_639_1.name.lower() if idioma else "unknown"


def registrar(grupo, passo, df):
    """Guarda quantos documentos e repositorios sobraram depois do passo."""
    funil.append({"grupo": grupo, "passo": passo, "documentos": len(df), "repositorios": df["repo_name"].nunique()})
    print(f"[{grupo}] {passo}: {len(df):,} docs / {df['repo_name'].nunique():,} repos", flush=True)


def extrair_specs():
    """Le specs.jsonl.gz linha a linha e grava o texto dos spec.md de todas as ferramentas (status 'done')."""
    info = con.sql(f"""select s.file_url_sha16, s.spec_tool, f.lang, s.file_first_commit_at
                       from '{DADOS}spec_files.parquet' s join '{DADOS}spec_content_features.parquet' f using(file_url_sha16)
                       where s.content_fetch_status='done'""").df()
    meta = {r.file_url_sha16: (r.spec_tool, r.lang, r.file_first_commit_at) for r in info.itertuples()}
    print(f"spec.md a extrair: {len(meta):,}", flush=True)

    colunas = ["file_url_sha16", "tool", "spec_role", "repo_name", "file_path", "lang", "date", "content_sha", "norm_sha", "content"]
    esquema = pa.schema([(c, pa.string()) for c in colunas])
    total, lote = 0, []

    def gravar(escritor, lote):
        colunas_dados = [pa.array(col, pa.string()) for col in zip(*lote)]
        escritor.write_table(pa.Table.from_arrays(colunas_dados, schema=esquema))

    with pq.ParquetWriter(BRUTO, esquema, compression="zstd") as escritor, \
            gzip.open(SPECMINE + "specs.jsonl.gz", "rt", encoding="utf-8") as arquivo:
        for linha in arquivo:
            d = json.loads(linha)
            m = meta.get(d["file_url_sha16"])
            if m is None or not (d.get("content") or "").strip():
                continue
            c = d["content"]
            lote.append([d["file_url_sha16"], m[0], d.get("spec_role"), d["repo_name"], d["file_path"], m[1],
                         (m[2] or "")[:10], hashlib.md5(c.encode()).hexdigest(), hash_normalizado(c), c])
            if len(lote) >= 5000:
                gravar(escritor, lote)
                total += len(lote)
                lote = []
        if lote:
            gravar(escritor, lote)
            total += len(lote)
    print(f"spec.md extraidos: {total:,}", flush=True)


def processar(pool, grupo, df, n_bruto, repos_bruto, idioma_conhecido):
    """Aplica os passos do funil a um grupo e grava corpus/<grupo>.parquet."""
    funil.append({"grupo": grupo, "passo": "bruto", "documentos": n_bruto, "repositorios": repos_bruto})
    print(f"[{grupo}] bruto: {n_bruto:,} docs / {repos_bruto:,} repos", flush=True)
    df = df.sort_values(["repo_name", "file_path"]).reset_index(drop=True)
    registrar(grupo, "conteudo nao vazio", df)

    # copias: primeiro as exatas, depois as quase-identicas
    df = df.drop_duplicates("content_sha", keep="first")
    registrar(grupo, "dedup exata (content_sha)", df)
    df = df.drop_duplicates("norm_sha", keep="first").copy()
    registrar(grupo, "dedup quase-identica", df)

    # texto padrao do modelo = linhas presentes em >= 1% dos documentos do grupo
    todas_linhas = pool.map(linhas_de_texto, df["content"], chunksize=500)   # uma vez por documento, em paralelo
    contagem = Counter()
    for linhas in todas_linhas:
        contagem.update(set(l.lower() for l in linhas))
    minimo = max(5, int(FRACAO_PADRAO * len(df)))
    padrao = {l for l, c in contagem.items() if c >= minimo}
    nome = grupo.replace("/", "_")
    (SAIDA / f"linhas_padrao_{nome}.txt").write_text(
        "\n".join(f"{c}\t{l}" for l, c in contagem.most_common() if c >= minimo), encoding="utf-8")
    del contagem
    print(f"[{grupo}] linhas-padrao (>= {minimo} docs): {len(padrao)}", flush=True)

    # palavras proprias (fora do texto padrao) e trecho usado para detectar o idioma
    palavras_proprias, trechos = [], []
    for linhas in todas_linhas:
        proprias = [l for l in linhas if l.lower() not in padrao]
        n = sum(len(l.split()) for l in proprias)
        palavras_proprias.append(n)
        trecho = "\n".join(proprias) if n >= 15 else " ".join(linhas)
        trechos.append(trecho[:1500])
    del todas_linhas
    df["own_words"] = palavras_proprias
    df["words"] = df["content"].map(lambda t: len(t.split()))
    df["n_sections"] = df["content"].map(lambda t: len(re.findall(r"^#{1,6} ", t, flags=re.M)))

    # idioma
    if not idioma_conhecido:
        df["lang"] = pool.map(detectar_idioma, trechos, chunksize=200)
    df["lang"].value_counts().to_csv(SAIDA / f"idiomas_{nome}.csv")
    df["lang_src"] = "spec_content_features" if idioma_conhecido else "lingua"
    df = df[df["lang"] == "en"].copy()
    registrar(grupo, "idioma = ingles", df)

    # idioma misto: o detector do SpecMine chama de ingles um texto em outro idioma que mantem
    # em ingles as palavras-chave do OpenSpec (Requirement, SHALL, WHEN/THEN)
    medidas = pool.map(medir, df["content"], chunksize=100)
    m = pd.DataFrame(medidas, columns=["n_linhas", "n_nao_latinas", "n_amostra", "n_amostra_nao_en"], index=df.index)
    df["frac_nonlatin"] = m["n_nao_latinas"] / m["n_linhas"].clip(lower=1)
    df["n_amostra"] = m["n_amostra"]
    df["frac_nonen"] = m["n_amostra_nao_en"] / m["n_amostra"].clip(lower=1)
    misto = pd.Series([eh_misto(a, b, c) for a, b, c in zip(df["frac_nonlatin"], df["n_amostra"], df["frac_nonen"])],
                      index=df.index, dtype=bool)
    df[misto][["repo_name", "file_path", "frac_nonlatin", "n_amostra", "frac_nonen"]].to_csv(
        SAIDA / f"descartados_misto_{nome}.csv", index=False)
    df = df[~misto].copy()
    registrar(grupo, "sem idioma misto", df)

    df.drop(columns=["norm_sha"]).to_parquet(PARTES / f"{nome}.parquet", index=False)


if __name__ == "__main__":
    if not BRUTO.exists():
        extrair_specs()
    pool = Pool(int(os.environ.get("PROCESSOS", 0)) or None)   # um conjunto de processos para todos os grupos (os modelos de idioma sao carregados uma vez por processo)

    # spec.md de todas as ferramentas
    bruto = con.sql(f"""select spec_tool, count(*) n, count(distinct repo_name) r from '{DADOS}spec_files.parquet'
                        group by 1""").df().set_index("spec_tool")
    assert set(bruto.index) == set(config.FERRAMENTAS), f"ferramentas do dataset diferentes de config: {sorted(bruto.index)}"
    for ferramenta in config.FERRAMENTAS:
        df = con.sql(f"select * from '{BRUTO}' where tool='{ferramenta}'").df()
        df["doc_type"] = "spec.md"
        processar(pool, f"{ferramenta}/spec.md", df, int(bruto.loc[ferramenta, "n"]), int(bruto.loc[ferramenta, "r"]), True)
        del df

    # design.md, proposal.md e tasks.md do openspec
    for tipo in config.ARTEFATOS_OPENSPEC:
        df = con.sql(f"""select repo_name, file_path, content, content_sha, fetch_status
                         from '{DADOS}openspec_artifact_files.parquet' where kind='{tipo}'""").df()
        n, repos = len(df), df["repo_name"].nunique()
        df = df[df["content"].fillna("").str.strip().str.len() > 0].copy()
        df["tool"], df["doc_type"], df["spec_role"], df["file_url_sha16"] = "openspec", tipo, None, None
        df["norm_sha"] = pool.map(hash_normalizado, df["content"], chunksize=500)
        df["date"] = df["file_path"].str.extract(r"archive/(\d{4}-\d{2}-\d{2})")[0]   # data vem do caminho
        processar(pool, f"openspec/{tipo}", df.drop(columns=["fetch_status"]), n, repos, False)
        del df

    pool.close()
    pool.join()
    pd.DataFrame(funil).to_csv(SAIDA / "funnel.csv", index=False)
    print(pd.DataFrame(funil).to_string(index=False))
