"""Etapa 2, passo 4 - rotulo final de cada documento (mencao e uso): dois juizes e um desempatador.

Cada juiz responde se o documento MENCIONA um padrao do GoF e, para cada padrao, se o ADOTA, EXCLUI ou so cita (NEUTRO).
Mencao: "sim" vale 1; "nao" e "duvida" valem 0.
Uso do documento (so quando "sim"): adota, se algum padrao e adotado; senao exclui, se algum e excluido; senao neutro.

Regra:
  - Os dois juizes rotulam cada documento (labels_muse.csv e labels_deepseek.csv).
  - Se CONCORDAM na mencao e no uso do documento, esse e o final.
  - Se DISCORDAM em um dos dois, um terceiro modelo (labels_claude.csv) responde: a mencao final e a maioria dos tres; o uso final e
    o da maioria dos juizes que disseram "sim" (sem maioria: neutro). Enquanto o terceiro nao responde, o final fica vazio.
  - Pares (documento, padrao): entra o padrao listado pela maioria dos juizes consultados no documento; uso = maioria entre eles
    (empate: neutro).
Saidas: colunas y_* e uso_* em sample.csv e consensus_pairs.csv (id, padrao, uso, juizes).
Com --piloto so le os arquivos *_piloto.csv, mostra os kappas e grava divergencias_piloto.csv para leitura.

Como pedir o desempate (depois de rotular com os dois juizes e de rodar este passo uma vez):
  python -I 02_auto_labeling/src/extract_texts.py --discordantes
  python -I 02_auto_labeling/src/label_llm.py --desempate --modelo anthropic/claude-sonnet-5.5 --apelido claude
  python -I 02_auto_labeling/src/consensus.py
Uso: python -I 02_auto_labeling/src/consensus.py [--piloto]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))        # config.py fica ao lado deste script
import config  # noqa: E402

USOS = ("adota", "exclui", "neutro")


def id_do_padrao(nome):
    """Nome do padrao como o juiz escreve -> id do grupo do dicionario ("Abstract Factory" -> abstract_factory)."""
    return str(nome).strip().lower().replace("façade", "facade").replace("-", " ").replace(" ", "_")


def uso_do_documento(usos):
    """Uso de um documento a partir dos usos dos padroes: adota > exclui > neutro."""
    return next((u for u in USOS if u in usos), "neutro")


def maioria(votos):
    """Voto com mais da metade; sem maioria: neutro."""
    uso, n = Counter(votos).most_common(1)[0]
    return uso if n > len(votos) / 2 else "neutro"


def ler_rotulos(apelido, obrigatorio=True, sufixo=""):
    """Rotulos de um modelo: id -> {y, uso, padroes {id do padrao: uso}, custo, bruto}. Ignora linhas com erro."""
    caminho = config.DADOS_ROTULAGEM / f"labels_{apelido}{sufixo}.csv"
    if not caminho.exists():
        if obrigatorio:
            sys.exit(f"falta {caminho.name}: rode label_llm.py com --apelido {apelido}")
        return {}
    r = pd.read_csv(caminho, encoding="utf-8-sig", keep_default_na=False)
    r = r[r["erro"] == ""].drop_duplicates("id", keep="last")
    saida = {}
    for linha in r.to_dict("records"):
        y = int(linha["rotulo"] == "sim")
        padroes = {}
        if y:
            for p in json.loads(linha["padroes"] or "[]"):
                pid = id_do_padrao(p.get("padrao", ""))
                usos = {p.get("uso")} | ({padroes[pid]} if pid in padroes else set())
                padroes[pid] = uso_do_documento(usos)
        saida[linha["id"]] = {"y": y, "uso": uso_do_documento(set(padroes.values())) if y else "",
                              "padroes": padroes, "custo": float(linha["custo_usd"] or 0), "bruto": linha}
    return saida


def kappa(a, b):
    """Kappa de Cohen entre dois vetores de categorias."""
    a, b = pd.Series(list(a)), pd.Series(list(b))
    p_obs = (a == b).mean()
    p_esp = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return (p_obs - p_esp) / (1 - p_esp) if p_esp < 1 else float("nan")


def discordam(a, b):
    return a["y"] != b["y"] or a["uso"] != b["uso"]


def concordancia(muse, deepseek, ids):
    """Imprime os kappas de mencao e de uso."""
    ya, yb = [muse[i]["y"] for i in ids], [deepseek[i]["y"] for i in ids]
    print(f"documentos com os dois rotulos: {len(ids)}; sim: muse {sum(ya)}, deepseek {sum(yb)}, ambos {sum(a & b for a, b in zip(ya, yb))}")
    igual = sum(a == b for a, b in zip(ya, yb)) / len(ids)
    print(f"mencao: concordancia {igual:.1%}; kappa {kappa(ya, yb):.2f} (criterio: >= 0,60)")
    ambos = [i for i in ids if muse[i]["y"] and deepseek[i]["y"]]
    if ambos:
        ua, ub = [muse[i]["uso"] for i in ambos], [deepseek[i]["uso"] for i in ambos]
        print(f"uso do documento ({len(ambos)} com sim nos dois): concordancia {sum(a == b for a, b in zip(ua, ub)) / len(ambos):.1%}; "
              f"kappa {kappa(ua, ub):.2f} | muse {dict(Counter(ua))} | deepseek {dict(Counter(ub))}")
    pares = [(i, p) for i in ambos for p in set(muse[i]["padroes"]) & set(deepseek[i]["padroes"])]
    if pares:
        ua, ub = [muse[i]["padroes"][p] for i, p in pares], [deepseek[i]["padroes"][p] for i, p in pares]
        print(f"uso por padrao ({len(pares)} pares citados pelos dois): concordancia {sum(a == b for a, b in zip(ua, ub)) / len(pares):.1%}; "
              f"kappa {kappa(ua, ub):.2f}")
    n = sum(discordam(muse[i], deepseek[i]) for i in ids)
    print(f"documentos que iriam ao desempate (mencao ou uso diferente): {n} ({n / len(ids):.1%})")


def piloto():
    muse, deepseek = ler_rotulos("muse", sufixo="_piloto"), ler_rotulos("deepseek", sufixo="_piloto")
    ids = sorted(set(muse) & set(deepseek))
    concordancia(muse, deepseek, ids)
    custo = {n: sum(r[i]["custo"] for i in ids) for n, r in (("muse", muse), ("deepseek", deepseek))}
    print(f"custo do piloto (usd): muse {custo['muse']:.4f}, deepseek {custo['deepseek']:.4f}; "
          f"estimativa para 10.000 documentos: {sum(custo.values()) * 10000 / max(1, len(ids)):.2f} + desempate")
    amostra = pd.read_csv(config.AMOSTRA, encoding="utf-8-sig")[["id", "tipo", "estrato", "repo_name", "file_path"]]
    linhas = []
    for i in ids:
        if discordam(muse[i], deepseek[i]):
            linha = {"id": i}
            for n, r in (("muse", muse), ("deepseek", deepseek)):
                for c in ("rotulo", "padroes", "justificativa"):
                    linha[f"{c}_{n}"] = r[i]["bruto"][c]
            linhas.append(linha)
    div = pd.DataFrame(linhas, columns=["id"] + [f"{c}_{n}" for n in ("muse", "deepseek") for c in ("rotulo", "padroes", "justificativa")])
    div.merge(amostra, on="id").to_csv(config.DADOS_ROTULAGEM / "divergencias_piloto.csv", index=False, encoding="utf-8-sig")
    print(f"{len(div)} divergencias em divergencias_piloto.csv")


def main():
    if "--piloto" in sys.argv:
        return piloto()
    amostra = pd.read_csv(config.AMOSTRA, encoding="utf-8-sig")
    muse, deepseek, claude = ler_rotulos("muse"), ler_rotulos("deepseek"), ler_rotulos("claude", obrigatorio=False)
    linhas, pares = [], []
    for i in amostra["id"]:
        a, b = muse.get(i), deepseek.get(i)
        saida = dict.fromkeys(["y_muse", "y_deepseek", "y_claude", "y_consenso", "uso_muse", "uso_deepseek", "uso_claude", "uso_consenso"], pd.NA)
        for nome, r in (("muse", a), ("deepseek", b)):
            if r:
                saida[f"y_{nome}"], saida[f"uso_{nome}"] = r["y"], r["uso"] or pd.NA
        juizes = None
        if a and b and not discordam(a, b):
            juizes = [a, b]
        elif a and b and i in claude:
            c = claude[i]
            saida["y_claude"], saida["uso_claude"] = c["y"], c["uso"] or pd.NA
            juizes = [a, b, c]
        if juizes:
            sim = [r for r in juizes if r["y"]]
            final = int(len(sim) > len(juizes) / 2)
            saida["y_consenso"] = final
            if final:
                saida["uso_consenso"] = maioria([r["uso"] for r in sim])
                for p in sorted({p for r in sim for p in r["padroes"]}):
                    votos = [r["padroes"][p] for r in sim if p in r["padroes"]]
                    if len(votos) > len(juizes) / 2:
                        pares.append({"id": i, "padrao": p, "uso": maioria(votos), "juizes": len(votos)})
        linhas.append(saida)
    finais = pd.DataFrame(linhas, index=amostra.index)
    for c in finais:
        amostra[c] = finais[c].astype("Int64") if c.startswith("y_") else finais[c]

    ids = [i for i in amostra["id"] if i in muse and i in deepseek]
    print(f"documentos sem rotulo de algum juiz: {len(amostra) - len(ids)}")
    concordancia(muse, deepseek, ids)
    disc = [i for i in ids if discordam(muse[i], deepseek[i])]
    print(f"desempatados: {sum(i in claude for i in disc)} de {len(disc)}")
    ainda = int(amostra["y_consenso"].isna().sum())
    print(f"documentos ainda sem rotulo final: {ainda}")
    if ainda:
        print("(rotule os que faltam e peca o desempate; a amostra so vale para avaliacao com todos rotulados)")
    rotulados = amostra.dropna(subset=["y_consenso"])
    if len(rotulados):
        por_ferramenta = rotulados.pivot_table(index="ferramenta", columns="conjunto", values="y_consenso", aggfunc="sum")
        print(f"positivos (rotulo final) por ferramenta e conjunto:\n{por_ferramenta.fillna(0).astype(int).to_string()}")
        print("uso final dos documentos positivos:", rotulados["uso_consenso"].value_counts().to_dict())
    amostra.to_csv(config.AMOSTRA, index=False, encoding="utf-8-sig")
    pd.DataFrame(pares, columns=["id", "padrao", "uso", "juizes"]).to_csv(
        config.DADOS_ROTULAGEM / "consensus_pairs.csv", index=False, encoding="utf-8-sig")
    print("gravado:", config.AMOSTRA)


if __name__ == "__main__":
    main()
