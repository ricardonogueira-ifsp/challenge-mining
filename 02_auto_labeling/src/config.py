"""Caminhos do repositorio. Se mudar alguma pasta de lugar, ajuste so aqui.

A unica fonte externa e o SpecMine (pasta com data/ e specs.jsonl.gz). Informe onde ela esta de um destes jeitos:
  - variavel de ambiente SPECMINE_DIR (recomendado);
  - ou coloque a pasta com o nome "specmine-zenodo" dentro deste repositorio.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]   # raiz do repositorio (Trabalho/)
# o ModernBERT-base (revisao fixada) fica numa pasta do proprio repositorio
os.environ.setdefault("HF_HUB_CACHE", str(REPO / "cache_hf"))
SPECMINE = Path(os.environ.get("SPECMINE_DIR", REPO / "specmine-zenodo"))
SPECMINE_DADOS = SPECMINE / "data"

# saidas da etapa 1 (o corpus em parquet fica fora do git)
# corpus final: sem copias identicas nem quase-identicas entre grupos (01_funnel/src/funnel_copies.py)
FUNIL = Path(os.environ.get("FUNIL_DIR", REPO / "01_funnel" / "data"))
FUNIL_PARTES = FUNIL / "funnel"        # corpus final: pasta com partes part_000.parquet, part_001.parquet... (cada uma abaixo de 100 MB, o limite do GitHub); coluna `tipo` = grupo
# saida intermediaria do funil por grupo (01_funnel/src/funnel_main.py), antes de remover as copias entre grupos
FUNIL_GRUPO = REPO / "01_funnel" / "data" / "by_group"

# ferramentas do SpecMine com conteudo (spec_files.spec_tool). As quatro ultimas sao grupos de atribuicao incerta
FERRAMENTAS_INCERTAS = ["root_bare", "docs_embedded", "specs_generic", "adhoc_other"]
FERRAMENTAS = ["openspec", "speckit", "caffeine", "conductor", "trae", "opencode", "dot_specs", "claude_code", "agent_os", "moai",
               "specweave", "kitty_specs", "codex", "zenflow", "gsd", "cursor", "kilocode"] + FERRAMENTAS_INCERTAS
ARTEFATOS_OPENSPEC = ["design.md", "proposal.md", "tasks.md"]   # so o OpenSpec tem outros arquivos com conteudo

# um grupo (tipo) por ferramenta e arquivo, no formato "<ferramenta>/<arquivo>"; cada grupo tem um parquet no corpus
TIPOS = [f"{f}/spec.md" for f in FERRAMENTAS] + [f"openspec/{a}" for a in ARTEFATOS_OPENSPEC]
ARQUIVOS = {t: t.replace("/", "_") for t in TIPOS}
# mesmo formato usado pelas etapas para achar o texto de um documento: tipo -> (grupo do corpus, filtro de papel)
TIPOS_BUSCA = {t: (t, None) for t in TIPOS}

# etapa 2: amostras (ficam fora do corpus; o texto e refeito a partir do corpus pelo caminho)
ROTULAGEM = REPO / "02_auto_labeling"
ENTRADA_ROTULAGEM = ROTULAGEM / "data"
DADOS_ROTULAGEM = ROTULAGEM / "data"
AMOSTRA = DADOS_ROTULAGEM / "sample.csv"   # 10.000 documentos; coluna `conjunto` = treino (75%) ou teste (25%)


# etapa 3 (E1): dicionario e presenca de padrao em cada documento do corpus
DICIONARIO = REPO / "03_strategies" / "dic" / "data" / "dictionary.yaml"
DADOS_E1 = REPO / "03_strategies" / "dic" / "data"
PRESENCA = DADOS_E1 / "presenca_docs.parquet"        # um documento por linha
OCORRENCIAS = DADOS_E1 / "ocorrencias.parquet"       # uma linha por (documento, linha, padrao)
# arquivos de treino montados no passo 2 da etapa 3 (documentos do conjunto de treino da amostra e dobras por repositorio)
DOCS_TREINO = DADOS_E1 / "documentos_treino.csv"
DOBRAS = DADOS_E1 / "repository_folds.csv"


# modelo base da etapa 5 (revisao fixada para o resultado nao mudar se o modelo for atualizado)
MODELO_BASE = "answerdotai/ModernBERT-base"
REVISAO_MODELO = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
SEMENTE = 20261117

# etapa 4 : TF-IDF + regressao logistica no documento inteiro, sem dicionario (so na amostra)
DADOS_BERT = REPO / "etapa4_bert_tfidf" / "resultados" / "dados"

# etapa 5 (E3): ModernBERT + LoRA no documento inteiro, sem dicionario (so na amostra)
DADOS_E3 = REPO / "03_strategies" / "bert" / "data"
MODELOS_E3 = REPO / "03_strategies" / "bert" / "models"     # adaptadores LoRA (~16 MB cada)

# etapa 6: avaliacao e graficos
DADOS_AVALIACAO = REPO / "etapa6_avaliacao" / "resultados" / "dados"


def corpus(nome):
    """Padrao dos arquivos do corpus final (todas as partes). O duckdb le o padrao como um unico corpus; filtre pela coluna `tipo`."""
    return FUNIL_PARTES / "part_*.parquet"


def lotes(nome, tamanho, colunas):
    """Lotes (pyarrow RecordBatch) do grupo `nome` (ex.: 'openspec/design.md') do corpus final, na ordem do funil. As partes sao lidas em ordem de
    nome e cada grupo ocupa grupos de linhas proprios (funnel_copies.py), entao so eles sao lidos. Cada parte termina em limite de grupo de linhas,
    e os grupos tem 5.000 linhas (multiplo dos tamanhos de lote usados), entao os lotes sao os mesmos de um arquivo unico."""
    import pyarrow.parquet as pq
    achou = False
    for arq in sorted(FUNIL_PARTES.glob("part_*.parquet")):
        pf = pq.ParquetFile(arq)
        j = pf.schema_arrow.names.index("tipo")
        quais = []
        for i in range(pf.num_row_groups):
            est = pf.metadata.row_group(i).column(j).statistics
            if est.min == nome:
                assert est.max == nome, "grupo de linhas com mais de um tipo"
                quais.append(i)
        if quais:
            achou = True
            yield from pf.iter_batches(batch_size=tamanho, columns=colunas, row_groups=quais)
    assert achou, f"grupo {nome!r} nao esta no corpus"


def resultados(etapa):
    """Pastas de saida da etapa (criadas se nao existirem). Devolve (dados, graficos)."""
    base = REPO / etapa / "resultados"
    dados = base / "dados"
    graficos = base / "graficos"
    dados.mkdir(parents=True, exist_ok=True)
    graficos.mkdir(parents=True, exist_ok=True)
    return dados, graficos
