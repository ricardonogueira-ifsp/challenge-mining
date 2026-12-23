"""Medida de idioma misto por documento (importado por 01_funil.py).

O detector do dataset (spec_content_features.lang) classifica como ingles documentos escritos em outro idioma
mas com as palavras-chave obrigatorias do OpenSpec em ingles (Requirement, Scenario, SHALL, WHEN/THEN).
A medida aqui e a fracao de linhas de texto corrido que nao estao em ingles:
  - frac_nonlatin: linhas com letras de escrita nao latina (chines, japones, coreano, cirilico etc.);
  - frac_nonen: das demais linhas (escrita latina, >= 30 caracteres, ate MAX_LINHAS espalhadas pelo documento),
    fracao que o lingua classifica como nao ingles.
"""
import re

_NONLATIN = re.compile(r"[Ѐ-ӿ֐-׿؀-ۿऀ-ॿ฀-๿"
                       r"぀-ヿ㐀-䶿一-鿿가-힯]")   # sem grego (simbolos cientificos)
_ASCII_LETTER = re.compile(r"[A-Za-z]")
_CODE_LIKE = re.compile(r"[/_@(){}<>=\\|]|[a-z][A-Z]")
MAX_LINHAS = 20
MIN_CHARS = 30
MIN_PALAVRAS = 5
FRAC_LETRAS_NAO_LATINAS = 0.30   # linha conta como nao latina se >= 30% das letras forem de escrita nao latina


LIM_NAO_LATINA = 0.05   # exclui se > 5% das linhas de texto forem de escrita nao latina
LIM_NAO_INGLES = 0.50   # ou se >= 50% das linhas avaliadas pelo lingua forem nao inglesas
MIN_AMOSTRA = 5         # minimo de linhas avaliadas para valer o criterio do lingua


def eh_misto(frac_nonlatin, n_amostra, frac_nonen):
    return (frac_nonlatin > LIM_NAO_LATINA) or (n_amostra >= MIN_AMOSTRA and frac_nonen >= LIM_NAO_INGLES)


def linha_nao_latina(l):
    n = len(_NONLATIN.findall(l))
    return n > 0 and n / (n + len(_ASCII_LETTER.findall(l))) >= FRAC_LETRAS_NAO_LATINAS


def prose_lines(t):
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    out = []
    for ln in t.splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or re.fullmatch(r"[-*_=|\s:]+", s):
            continue
        s = re.sub(r"^[-*+>\d.)\s\[\]xX]+", "", s)
        s = re.sub(r"[*_`]", "", s).strip()
        if s:
            out.append(s)
    return out


_det = None


def _detector():
    global _det
    if _det is None:
        from lingua import Language, LanguageDetectorBuilder
        L = Language
        _det = LanguageDetectorBuilder.from_languages(
            L.ENGLISH, L.SPANISH, L.PORTUGUESE, L.GERMAN, L.FRENCH, L.CHINESE, L.JAPANESE, L.KOREAN,
            L.RUSSIAN, L.VIETNAMESE, L.ITALIAN, L.TURKISH, L.INDONESIAN).build()
    return _det


def medir(content):
    """Retorna (linhas, linhas_nao_latinas, linhas_amostradas, linhas_amostradas_nao_ingles)."""
    lines = prose_lines(content)
    nonlatin = [linha_nao_latina(l) for l in lines]
    latin = [l for l, nl in zip(lines, nonlatin)
             if not nl and not _NONLATIN.search(l) and len(l) >= MIN_CHARS
             and len(l.split()) >= MIN_PALAVRAS and not _CODE_LIKE.search(l)]
    if len(latin) > MAX_LINHAS:   # amostra espalhada e deterministica
        step = len(latin) / MAX_LINHAS
        latin = [latin[int(i * step)] for i in range(MAX_LINHAS)]
    det = _detector()
    nonen = 0
    for l in latin:
        lang = det.detect_language_of(l)
        if lang is not None and lang.iso_code_639_1.name.lower() != "en":
            nonen += 1
    return len(lines), sum(nonlatin), len(latin), nonen
