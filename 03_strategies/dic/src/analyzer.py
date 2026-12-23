"""Analisador do dicionario dos padroes de projeto do GoF em texto de especificacao, linha a linha. Uma ocorrencia e um par
(linha, regra). Tres formas de regra: o nome completo (linha a linha, sem janela); expressao (regex); e o nome (ancora) com palavra
companheira na janela de +-3 palavras. So texto: identificadores de codigo e blocos de codigo nao contam.
Cada ocorrencia e marcada como exclusao (o documento rejeita o padrao) ou nao, pela secao `exclusao` do dicionario.
Regras: R2 = a linha e limpa de caminhos, links e identificadores ADR/RFC antes de casar; compostos contam 1 palavra;
R1 = nomes de 1 palavra (campo `ancora`) so valem com companheira na janela.
Uso como modulo: avaliar_documento(texto) devolve a lista de ocorrencias; rodar_testes() executa os testes do dicionario.
Ocorrencia = (padrao, grupo, familia, forca, linha, secao, trecho, extra, em_cabecalho, companheira, com_documento, via, exclusao).
Uso direto: python -I etapa3_e1_dicionario/src/analisador.py   (testes do dicionario)
"""
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from text_window import _COMPOSTOS, PALAVRAS_DOCUMENTO, limpar_linha, normalizar_caso, segmentos  # noqa: E402

NUM = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
MAX_TRECHO = 10**9      # fase 33: sem corte do trecho
_EDGE = " \t\"'()[]{}<>,*_#=+~`"
_PONTA = ".,:;!?"
_cfg = None
_opts = {"dicionario": ROOT.parent / "data" / "dictionary.yaml", "prefiltro": True}


def _flex_hifen(rx):
    """Para o pre-filtro: cada '-' fora de classe de caracteres vira separador opcional (hifen, espaco, barra)."""
    sep = "[-\\s/‐-—]?"
    out, in_cls, prev = [], False, ""
    for ch in rx:
        if ch == "[":
            in_cls = True
        elif ch == "]":
            in_cls = False
        if ch == "-" and not in_cls and prev != "?":   # "(?-i:" e classes de caracteres ficam intactas
            out.append(sep)
        else:
            out.append(ch)
        prev = ch
    return "".join(out)


def achatar(padroes):
    """O YAML e organizado por padrao (grupo): cada padrao traz seus nomes completos e suas regras. Devolve as duas listas planas que o motor usa."""
    nomes, regras = [], []
    for gid, g in padroes.items():
        for n in g.get("nomes_completos", []):
            nomes.append({"id": n["id"], "grupo": gid, "regex": n["regex"]})
        for r in g["regras"]:
            regras.append({**r, "grupo": gid})
    return nomes, regras


def carregar():
    d = yaml.safe_load(Path(_opts["dicionario"]).read_text(encoding="utf-8"))
    ph = d["placeholders"]

    def sub(s):
        for k, v in ph.items():
            s = s.replace("{" + k + "}", v)
        return s

    glob = {w.lower() for w in d["palavras_de_padrao"]}
    cap = set(d.get("exigir_maiuscula", []))     # sufixos de regra cuja ocorrencia deve comecar com maiuscula no texto original
    nomes, regras = achatar(d["padroes"])
    ids = [p["id"] for p in regras]
    assert len(ids) == len(set(ids)), "ids repetidos"
    pats, alt = [], []
    for p in regras:
        anc = p.get("ancora") or []
        rgx = p.get("regex") or []
        assert anc or rgx or p.get("so_nome_regex"), f"padrao sem regex nem ancora: {p['id']}"
        comp = glob | {w.lower() for w in p.get("companheiras", [])}
        assert not (comp & PALAVRAS_DOCUMENTO), f"palavra de documento como companheira em {p['id']}"
        pats.append({
            "id": p["id"], "grupo": p["grupo"], "familia": p.get("familia", "E"), "forca": p["forca"], "cap": p["id"].rsplit("_", 1)[1] in cap,
            "extrai": p.get("extrai"), "comp": comp,
            "rx": [re.compile(sub(x), re.I) for x in rgx], "anc": [re.compile(x, re.I) for x in anc],
            "so_nome": p.get("so_nome", bool(anc) and p["forca"] == "forte"),
            "so_rx": [re.compile(sub(x), re.I) for x in p.get("so_nome_regex", [])],
            "ctx": re.compile(sub(p["contexto"]), re.I) if p.get("contexto") else None,
            "ex": re.compile(sub(p["exclui"]), re.I) if p.get("exclui") else None,
            "cn": re.compile(sub(p["com_nome"]), re.I) if p.get("com_nome") else None})
        for x in p.get("so_nome_regex", []):
            alt.append("(?:" + _flex_hifen(sub(x)) + ")")
        for x in rgx:
            alt.append("(?:" + _flex_hifen(sub(x)).replace("(?P<n>", "(?:") + ")")
        for x in anc:   # ancora: tira ^ e $ e deixa a palavra
            alt.append("(?:" + _flex_hifen(x.lstrip("^").rstrip("$")) + ")")
    # o pre-filtro e feito no texto bruto: precisa conhecer tambem as grafias brutas dos compostos (publish/subscribe -> pub-sub)
    alt += ["(?:" + rx.pattern + ")" for rx, _ in _COMPOSTOS]
    nomes1 = [(n["id"], n["grupo"], [re.compile(sub(x), re.I) for x in n["regex"]], n["id"].rsplit("_", 1)[1] in cap) for n in nomes]   # marcadores {X} tambem nos nomes completos
    return {
        "ignorar": {g: re.compile(sub(v["ignorar"]), re.I) for g, v in d["padroes"].items() if v.get("ignorar")},
        "nomes1": nomes1,
        "pre_nomes": re.compile(d["prefiltro_nomes"], re.I),
        "nome_rx": {g: [re.compile(sub(x), re.I) for x in v["nome_regex"]] for g, v in d["padroes"].items()},
        "excl": {k: (v if k == "janela_palavras" else re.compile(v, re.I)) for k, v in d["exclusao"].items()},
        "testes_excl": [x for x in d.get("testes_exclusao", []) if "texto" in x],
        "testes_excl_doc": [x for x in d.get("testes_exclusao", []) if "documento" in x],
        "pats": pats, "pre": re.compile("|".join(alt), re.I), "n": d.get("janela_n", 3),
        "excl_global": [re.compile(x, re.I) for x in d["regras_gerais"]["exclusoes_linha"]],
        "testes": d.get("testes", []),
    }


def cfg():
    global _cfg
    if _cfg is None:
        _cfg = carregar()
    return _cfg


def num(txt):
    t = txt.lower()
    return NUM.get(t) or (int(t) if t.isdigit() else None)


def _tokens(seg):
    """Tokens (palavra sem pontuacao nas pontas) com posicao no segmento."""
    out = []
    for m in re.finditer(r"\S+", seg):
        t = m.group().strip(_EDGE).rstrip(_PONTA).strip(_EDGE)
        if t:
            out.append((t, m.start(), m.end()))
    return out


def _janela(toks, i0, i1, n):
    """Palavras (minusculas) dentro de n UL antes de i0 e depois de i1 (indices de token, i1 inclusive)."""
    return [t[0].lower() for t in toks[max(0, i0 - n):i0]] + [t[0].lower() for t in toks[i1 + 1:i1 + 1 + n]]


def _achar(rx, texto, maiuscula):
    """Primeira ocorrencia de rx em texto; com `maiuscula`, so vale a que comeca com letra maiuscula no texto original (uniforme para todos os padroes)."""
    if not maiuscula:
        return rx.search(texto)
    return next((m for m in rx.finditer(texto) if m.group(0)[:1].isupper()), None)


def avaliar_segmento(seg, linha=None):
    c = cfg()
    n = c["n"]
    toks_original = _tokens(seg)
    out = []
    original = seg
    for p in c["pats"]:
        ig = c["ignorar"].get(p["grupo"])               # frases que nao contam para o padrao saem antes de casar
        seg = ig.sub(" ", original) if ig else original
        if ig:
            toks = _tokens(seg)
        else:
            toks = toks_original
        if p["ex"] and p["ex"].search(seg):
            continue
        if p["cn"] and not p["cn"].search(linha if linha is not None else seg):   # apelido so vale com o nome oficial na mesma linha
            continue
        achado = None   # (i0, i1, companheira, extra)
        via = "regex"
        for rx in p["rx"]:
            m = _achar(rx, seg, p["cap"])
            if not m:
                continue
            if p["forca"] == "apoio" and not (p["ctx"] and p["ctx"].search(seg)):
                continue
            idx = [k for k, (_, s, e) in enumerate(toks) if s < m.end() and e > m.start()] or [0]
            extra = None
            if p["extrai"] == "quantidade":
                ns = sorted({num(x.group("n")) for r2 in p["rx"] for x in r2.finditer(seg) if "n" in r2.groupindex} - {None})
                extra = ",".join(str(v) for v in ns if 2 <= v <= 10) or None
                if extra is None:
                    continue
            achado = (idx[0], idx[-1], None, extra)
            break
        if achado is None:
            for i, (t, _, _) in enumerate(toks):
                if not any(a.match(t) for a in p["anc"]) or (p["cap"] and not t[:1].isupper()):
                    continue
                if p["forca"] == "apoio" and not (p["ctx"] and p["ctx"].search(seg)):
                    continue
                comp = next((w for w in _janela(toks, i, i, n) if w in p["comp"]), None)
                if comp is None:
                    continue
                extra = None
                if p["extrai"] == "quantidade":
                    mm = re.match(r"([a-z0-9]+)-layer", t.lower())
                    v = num(mm.group(1)) if mm else None
                    if v is None or not 2 <= v <= 10:
                        continue
                    extra = str(v)
                achado, via = (i, i, comp, extra), "ancora_companheira"
                break
        if achado is None and (p["so_nome"] or p["so_rx"]) and p["forca"] == "forte":
            for rx in p["so_rx"]:                    # expressoes que valem sozinhas (nome sozinho dos padroes fortes)
                m = rx.search(seg)
                if m:
                    idx = [k for k, (_, s, e) in enumerate(toks) if s < m.end() and e > m.start()] or [0]
                    achado, via = (idx[0], idx[-1], None, None), "so_nome_regex"
                    break
            if achado is None and p["so_nome"]:      # a ancora sem companheira
                for i, (t, _, _) in enumerate(toks):
                    if any(a.match(t) for a in p["anc"]):
                        achado, via = (i, i, None, None), "so_nome_ancora"
                        break
        if achado is None:
            continue
        i0, i1, comp, extra = achado
        doc = any(w in PALAVRAS_DOCUMENTO for w in _janela(toks, i0, i1, n))
        out.append({"padrao": p["id"], "grupo": p["grupo"], "familia": p["familia"], "forca": p["forca"],
                    "companheira": comp, "extra": extra, "com_documento": doc, "trecho": seg[:MAX_TRECHO], "via": via})
    return out


def avaliar_linha(raw, em_cab=False):
    c = cfg()
    s = re.sub(r"[*`]", "", raw.strip().replace("\r", ""))
    if em_cab:
        s = s.lstrip("#").strip()
    if not s:
        return []
    if _opts["prefiltro"] and not c["pre"].search(s):
        return []
    s = normalizar_caso(limpar_linha(s))
    if any(x.search(s) for x in c["excl_global"]):
        return []
    vistos, out = set(), []
    for seg in segmentos(s):
        for o in avaliar_segmento(seg, s):
            if (o["padrao"], PREC[o["via"]]) not in vistos:      # uma ocorrencia por padrao e forma de regra em cada linha (a escolha final por par esta em um_por_linha_padrao)
                vistos.add((o["padrao"], PREC[o["via"]]))
                out.append(o)
    return out


def nomes_da_linha(raw):
    """Nomes completos que casam na linha: devolve (linha limpa, [(id, grupo)])."""
    c = cfg()
    s1 = re.sub(r"[*`]", "", raw.strip().lstrip("#")).strip()      # nome completo: mesma limpeza de linha das demais regras
    if not s1 or (_opts["prefiltro"] and not c["pre_nomes"].search(s1)):
        return s1, []
    achados = []
    for pid, grp, rxs, cap in c["nomes1"]:
        ig = c["ignorar"].get(grp)
        s2 = ig.sub(" ", s1) if ig else s1
        if any(_achar(r, s2, cap) for r in rxs):
            achados.append((pid, grp))
    return s1, achados


def contextos(linhas):
    """Contexto de cada linha para a regra de exclusao: dentro de um bloco "Alternatives considered:", cabecalho da tabela
    em que a linha esta e fim da linha anterior quando a linha atual continua a mesma frase."""
    x = cfg()["excl"]
    saida, bloco, tabela, anterior = [], False, None, ""
    for ln in linhas:
        bruto = ln.strip()
        s = re.sub(r"[*`]", "", bruto)
        if not s:
            saida.append({})
            tabela, anterior = None, ""
            continue
        if s.startswith("#"):
            saida.append({})
            bloco, tabela, anterior = False, None, ""
            continue
        item = bool(re.match(r"(?:[-*+]|\d+[.)])\s", bruto))
        linha_tabela = s.startswith("|")
        continua = bool(anterior) and not item and not linha_tabela and not bruto.startswith("**") and not re.search(r"[.!?:|]$", anterior)
        cabecalho = tabela
        if linha_tabela and tabela is None:
            tabela = [c.strip() for c in s.strip("|").split("|")]
        elif not linha_tabela:
            tabela = None
        if x["rotulo_alternativas"].search(s):
            bloco = True
        elif bloco and not (item or linha_tabela or continua or ln[:1].isspace()):
            bloco = False
        saida.append({"alternativas": bloco and not x["escolhida"].search(s), "cabecalho": cabecalho,
                      "anterior": anterior if continua else ""})
        anterior = s
    return saida


def eh_exclusao(linha, secao, grupo, ctx=None):
    """A mencao do padrao `grupo` nesta linha o rejeita? Secao de alternativas rejeitadas; bloco "Alternatives considered:";
    linha de tabela marcada como rejeitada ou nome na coluna de alternativas; titulo "X over <nome>"; negacao antes do nome
    (sem um "use", "with" etc. entre os dois, olhando tambem o fim da linha anterior se a frase continua) ou rejeicao logo
    depois do nome. Olha a primeira forma do nome que aparece na linha."""
    c = cfg()
    x = c["excl"]
    ctx = ctx or {}
    if secao and x["secoes"].search(secao):
        return True
    s = re.sub(r"[*`]", "", linha).strip()
    alternativas = ctx.get("alternativas") or bool(x["rotulo_alternativas"].search(s))
    for rx in c["nome_rx"][grupo]:
        achados = list(rx.finditer(s))
        for m in achados:
            if alternativas and not x["veredito"].search(s[:m.start()]):
                return True
            if s.startswith("|"):
                celulas = [y.strip() for y in s.strip("|").split("|")]
                if any(x["celula_rejeitada"].search(y) for y in celulas):
                    return True
                coluna, cab = s[:m.start()].count("|") - 1, ctx.get("cabecalho")
                if cab and 0 <= coluna < len(cab) and x["coluna_alternativas"].search(cab[coluna]):
                    return True
            if x["preterido"].search(s[:m.start()]):
                return True
            trecho = (ctx.get("anterior", "") + " " + s[:m.start()]).strip()
            antes = " ".join(re.split(r"[.;!?]\s", trecho)[-1].split()[-x["janela_palavras"]:])
            pistas = list(x["antes"].finditer(antes))
            if pistas and not x["cancela"].search(antes[pistas[-1].end():]):
                return True
            if x["depois"].search(re.split(r"[.;!?](?:\s|$)", s[m.end():m.end() + 100])[0]):
                return True
        if achados:
            return False
    return False


def avaliar_documento(texto):
    t = re.sub(r"<!--.*?-->", lambda m: "\n" * m.group(0).count("\n"), texto, flags=re.S)
    t = re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), t, flags=re.S)
    occ, secao = [], ""
    for i, ln in enumerate(t.split("\n"), 1):
        s = ln.strip()
        if not s:
            continue
        em_cab = s.startswith("#")
        if em_cab:
            secao = re.sub(r"[*`]", "", s)       # titulo da secao inteiro (fase 33: sem corte de 120 caracteres)
        s1, nomes = nomes_da_linha(ln)
        for pid, grp in nomes:
            occ.append((pid, grp, "E", "forte", i, secao, s1[:MAX_TRECHO], None, em_cab, None, False, "nome_completo"))
        for o in avaliar_linha(ln, em_cab):
            occ.append((o["padrao"], o["grupo"], o["familia"], o["forca"], i, secao, o["trecho"], o["extra"], em_cab,
                        o["companheira"], o["com_documento"], o["via"]))
    if not occ:
        return []
    linhas = t.split("\n")
    ctx = [{} for _ in linhas]     # fase 33 (versao parcial): a exclusao so olha a propria linha e o titulo da secao; sem contexto de varias linhas
    return [(*o, eh_exclusao(linhas[o[4] - 1], o[5], o[1], ctx[o[4] - 1])) for o in um_por_linha_padrao(occ)]


# precedencia da forma de regra quando varias casam no mesmo par (linha, padrao): fica a mais especifica; empate: a primeira ocorrencia
PREC = {"nome_completo": 1, "regex": 2, "ancora_companheira": 2, "so_nome_regex": 3, "so_nome_ancora": 3}


# quando varias regras do mesmo padrao marcam a mesma linha, fica uma so, nesta ordem (sufixo do id da regra)
ORDEM = {"nome": 1, "rotulo": 2, "pattern": 3, "lista": 4, "apelido": 5, "classe": 6, "janela": 7}


def um_por_linha_padrao(occ):
    """Um par (linha, padrao) so aparece uma vez: a regra de maior precedencia que o marca (assim uma linha e uma evidencia so)."""
    melhor = {}
    for o in occ:
        k = (o[4], o[1])
        if k not in melhor or ORDEM[o[0].rsplit("_", 1)[1]] < ORDEM[melhor[k][0].rsplit("_", 1)[1]]:
            melhor[k] = o
    return [o for o in occ if melhor[(o[4], o[1])] is o]


def ids_da_linha(raw, em_cab=False):
    """Ids (regras e nomes completos) que marcam a linha: as duas passadas de avaliar_documento."""
    nomes = nomes_da_linha(raw)[1]
    ids = {pid for pid, _ in nomes} | {grp for _, grp in nomes}      # nos testes, o id do grupo vale para qualquer nome completo
    return ids | {o["padrao"] for o in avaliar_linha(raw, em_cab)}


def rodar_testes():
    c = cfg()
    falhas = 0
    for t in c["testes"]:
        disparou = t["id"] in ids_da_linha(t["texto"])
        if disparou != t["casa"]:
            falhas += 1
            print(f"FALHA [{t['id']}] esperado casa={t['casa']}: {t['texto']}")
    for t in c["testes_excl"]:
        if eh_exclusao(t["texto"], "", t["grupo"]) != t["exclui"]:
            falhas += 1
            print(f"FALHA exclusao [{t['grupo']}] esperado exclui={t['exclui']}: {t['texto']}")
    for t in c["testes_excl_doc"]:
        marcas = [o[12] for o in avaliar_documento(t["documento"]) if o[1] == t["grupo"]]
        if not marcas or all(marcas) != t["exclui"]:
            falhas += 1
            print(f"FALHA exclusao no documento [{t['grupo']}] esperado exclui={t['exclui']}: {marcas} {t['documento']!r}")
    total = len(c["testes"]) + len(c["testes_excl"]) + len(c["testes_excl_doc"])
    print(f"testes: {total - falhas}/{total} ok ({len(c['testes_excl']) + len(c['testes_excl_doc'])} de exclusao); {len(c['pats'])} regras")
    if falhas:
        raise SystemExit(1)


if __name__ == "__main__":
    rodar_testes()
