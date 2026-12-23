"""Pre-processamento de linha e janela de +-3 unidades lexicais (UL).
Regras do plano (R1 e R2):
  - UL = uma palavra; palavra com hifen conta 1; compostos registrados (event driven = event-driven) tambem contam 1;
  - caminhos, nomes de arquivo, links e identificadores ADR/RFC sao removidos antes de casar (R2);
  - a janela nao atravessa . ; : ! ? nem |.
Importado pelo analisador.
"""
import re

_DASHES = re.compile(r"[‐‑‒–—]")
_URL = re.compile(r"https?://\S+|www\.\S+")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_EXT = re.compile(r"\.(?:md|txt|pdf|rst|json|ya?ml|toml|ts|tsx|js|jsx|mjs|py|go|rs|java|kt|cs|sh|rb|php|swift|dart|vue|svelte|scala|cpp|cc|hpp|h)(?::\d+)?$", re.I)
_ID_DOC = re.compile(r"^(?:adr|rfc)-?\d+$", re.I)
_DIRS = {"docs", "doc", "src", "specs", "spec", "openspec", "changes", "archive", "packages", "apps", "lib", "app", "test",
         "tests", "internal", "pkg", "cmd", "adr", "adrs", "specify", "memory", "scripts", "tools", "contracts", "design"}
_EDGE = " \t\"'()[]{}<>,*_#=+~`"
_PONTA = ".,:;!?"
ARQUIVO = "<arquivo>"

# palavras que referenciam documentos (R2): nunca valem como palavra identificadora
PALAVRAS_DOCUMENTO = {"document", "documents", "documentation", "doc", "docs", "diagram", "diagrams", "overview", "review",
                      "reviews", "record", "records", "readme", "guide", "handbook", "wiki", "page", "pages", "file", "files",
                      "section", "sections", "chapter", "adr", "adrs", "rfc", "rfcs", ARQUIVO}

_COMPOSTOS = [(re.compile(p, re.I), c) for p, c in [
    (r"\babstract[\s]+factory\b", "abstract-factory"), (r"\bfactory[\s]+method\b", "factory-method"),
    (r"\btemplate[\s]+method\b", "template-method"), (r"\bchain[\s]+of[\s]+responsibility\b", "chain-of-responsibility"),
    (r"\bvirtual[\s]+constructor\b", "virtual-constructor"), (r"\bobjects[\s]+for[\s]+states\b", "objects-for-states"),
    (r"\bpublish[\s/]+(?:and[\s]+)?subscribe\b", "publish-subscribe"), (r"\bpub[\s/]+sub\b", "pub-sub"),
    (r"\bgang[\s]+of[\s]+four\b", "gang-of-four"),
]]
_FRONTEIRA = re.compile(r"[.;:!?](?:\s+|$)")


def _eh_caminho(t):
    if _EXT.search(t) or _ID_DOC.match(t):
        return True
    if t.startswith(("/", "./", "../", "~/")) and len(t) > 1 and re.search(r"[A-Za-z0-9]", t):   # "/" solta e separador, nao caminho
        return True
    n = t.count("/")
    if n >= 1 and t.endswith("/"):
        return True
    if n >= 2 and any(seg.lower() in _DIRS for seg in t.split("/")):
        return True
    return False


def limpar_linha(s):
    """R2: tira URLs, destinos de link, caminhos e nomes de arquivo; o resto da linha continua."""
    s = _LINK.sub(r"\1", s)
    s = _URL.sub(f" {ARQUIVO} ", s)
    out = []
    for t in s.split():
        core = t.strip(_EDGE).rstrip(_PONTA)
        out.append(ARQUIVO if core and _eh_caminho(core) else t)
    return " ".join(out)


def normalizar(s):
    s = _DASHES.sub("-", s).lower()
    for rx, c in _COMPOSTOS:
        s = rx.sub(c, s)
    return s


def normalizar_caso(s):
    """Como normalizar(), mas preserva maiusculas (as siglas DDD, MVC, CQRS sao sensiveis a maiusculas)."""
    s = _DASHES.sub("-", s)
    for rx, c in _COMPOSTOS:
        s = rx.sub(c, s)
    return s


def segmentos(s):
    return [x for x in _FRONTEIRA.split(s.replace("|", " . ")) if x.strip()]
