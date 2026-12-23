"""Etapa 2, passo 2 - monta o arquivo que vai para a rotulagem por LLM.

Grava resultados/dados/entrada_rotulagem.jsonl com uma linha por documento: so o id e o texto, SEM os blocos de codigo (entre ```),
que nao contam como mencao, e depois cortado em 60.000 caracteres.
Tipo, caminho, repositorio e resultado do dicionario NAO entram no arquivo. O texto vem do corpus da etapa 1.
Por padrao so entram os documentos que os dois juizes (Muse e o segundo) ainda nao rotularam. Com --todos entram todos.
Com --piloto grava entrada_rotulagem_piloto.jsonl com 200 documentos do TREINO (sorteio equilibrado entre ferramentas e estratos).
Com --discordantes grava entrada_rotulagem_desempate.jsonl so com os documentos em que os juizes discordaram (mencao ou uso) e o terceiro
modelo ainda nao respondeu (a regra do rotulo final esta em consensus.py).
Uso: python -I 02_auto_labeling/src/extract_texts.py [--todos | --piloto | --discordantes]
"""
import json
import re
import sys
from pathlib import Path

import duckdb
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))        # config.py fica ao lado deste script
import config  # noqa: E402

SAIDA = config.DADOS_ROTULAGEM / "entrada_rotulagem.jsonl"
MAX_CHARS = 60000
N_PILOTO = 200


def sem_blocos_de_codigo(texto):
    """Troca cada bloco ``` ... ``` por uma linha vazia (a mesma remocao que o dicionario faz)."""
    return re.sub(r"```.*?```", " ", texto, flags=re.S)


def texto_dos_documentos(con, tipo, x):
    """Texto (coluna content do corpus) dos documentos x do mesmo tipo."""
    arq, papel = config.TIPOS_BUSCA[tipo]
    con.register("chaves", x[["repo_name", "file_path"]].drop_duplicates())
    filtro = f"and p.spec_role = '{papel}'" if papel else ""
    consulta = (f"select p.repo_name, p.file_path, p.content from '{config.corpus(arq).as_posix()}' p "
                f"join chaves using (repo_name, file_path) where p.tipo = '{arq}' {filtro}")
    return con.sql(consulta).df().drop_duplicates(["repo_name", "file_path"])


def main():
    docs = pd.read_csv(config.AMOSTRA, encoding="utf-8-sig")
    assert docs["id"].is_unique, "ids repetidos"
    saida = SAIDA
    if "--discordantes" in sys.argv:
        difere = (docs["y_muse"] != docs["y_deepseek"]).fillna(False).astype(bool) | (docs["uso_muse"].fillna("") != docs["uso_deepseek"].fillna(""))
        docs = docs[difere & docs["y_muse"].notna() & docs["y_deepseek"].notna() & docs["y_claude"].isna()]
        saida = SAIDA.with_name("entrada_rotulagem_desempate.jsonl")
    elif "--piloto" in sys.argv:
        treino = docs[docs["conjunto"] == "treino"].sample(frac=1, random_state=config.SEMENTE)
        # uma volta por (ferramenta, estrato) de cada vez, para o piloto cobrir os grupos pequenos
        vez = treino.groupby(["ferramenta", "estrato"]).cumcount()
        docs = treino.assign(vez=vez).sort_values("vez", kind="stable").head(N_PILOTO)
        saida = SAIDA.with_name("entrada_rotulagem_piloto.jsonl")
    elif "--todos" not in sys.argv:
        docs = docs[docs["y_muse"].isna() | docs["y_deepseek"].isna()]
    docs = docs[["id", "tipo", "repo_name", "file_path"]]

    con = duckdb.connect()
    partes = [x.merge(texto_dos_documentos(con, tipo, x), on=["repo_name", "file_path"], how="left")
              for tipo, x in docs.groupby("tipo")]
    docs = pd.concat(partes, ignore_index=True)
    faltam = docs[docs["content"].isna()]
    if len(faltam):
        raise SystemExit(f"{len(faltam)} documentos sem texto no corpus (ids: {', '.join(faltam['id'].head(10))})")

    with open(saida, "w", encoding="utf-8") as f:
        for r in docs.sort_values("id").itertuples():
            f.write(json.dumps({"id": r.id, "texto": sem_blocos_de_codigo(r.content)[:MAX_CHARS]}, ensure_ascii=False) + "\n")
    print(f"{len(docs)} documentos gravados em {saida}")


if __name__ == "__main__":
    main()
