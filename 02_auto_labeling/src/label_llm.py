"""Etapa 2, passo 3 - rotulagem por LLM (opcional e PAGA): rotula os documentos de resultados/dados/entrada_rotulagem.jsonl
com um modelo da OpenRouter. Rode uma vez por juiz (muse e deepseek).

O modelo recebe so as instrucoes (data/prompt_pt.txt, em portugues; data/prompt_en.txt e so uma traducao) e o texto do documento. Resposta: sim, nao ou duvida.
ATENCAO: o texto dos documentos e enviado a um servico de terceiros. Custo de referencia: ~US$ 0,0004 por documento e por modelo.
A chave vem da variavel de ambiente OPENROUTER_API_KEY e nunca e gravada. Saida: resultados/dados/labels_<apelido>.csv.
Se parar no meio, rode de novo: os documentos ja rotulados sem erro sao pulados.

Uso (a partir da pasta do repositorio):
  python -I 02_auto_labeling/src/label_llm.py --modelo meta/muse-ember --apelido muse [--piloto] [--limite 5] [--paralelo 8]
  python -I 02_auto_labeling/src/label_llm.py --modelo ~deepseek/deepseek-v4-flash-latest --apelido deepseek [--piloto]
Terceiro modelo, so onde os dois discordaram (depois de extract_texts.py --discordantes):
  python -I 02_auto_labeling/src/label_llm.py --desempate --modelo anthropic/claude-sonnet-5.5 --apelido claude
No piloto (--piloto) a saida e labels_<apelido>_piloto.csv.
Use --limite 5 para um teste barato.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))        # config.py fica ao lado deste script
import config  # noqa: E402


URL = "https://openrouter.ai/api/v1/chat/completions"
VALIDOS = ("sim", "nao", "duvida")
CAMPOS = ["id", "rotulo", "padrao_citado", "trecho", "padroes", "justificativa", "modelo_resposta", "custo_usd", "erro"]


def perguntar(chave, modelo, instrucoes, texto):
    """Uma chamada a API. Devolve a resposta em JSON."""
    corpo = {"model": modelo, "temperature": 0, "max_tokens": 3000, "reasoning": {"effort": "low"},
             "messages": [{"role": "system", "content": instrucoes}, {"role": "user", "content": "DOCUMENTO:\n\n" + texto}]}
    req = urllib.request.Request(URL, data=json.dumps(corpo).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {chave}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())


def primeiro_objeto_valido(mensagem):
    """Primeiro objeto JSON da resposta com rotulo valido e, se "sim", padroes com uso valido (None se nao houver).
    Alguns modelos escrevem um rascunho antes da resposta."""
    leitor, i = json.JSONDecoder(), mensagem.find("{")
    while i >= 0:
        try:
            dados, fim = leitor.raw_decode(mensagem, i)
        except json.JSONDecodeError:
            dados, fim = None, i + 1
        if isinstance(dados, dict) and dados.get("rotulo") in VALIDOS:
            padroes = dados.get("padroes") or []
            if all(isinstance(p, dict) and p.get("uso") in ("adota", "exclui", "neutro") for p in padroes) \
                    and (dados["rotulo"] != "sim" or padroes):
                return dados
        i = mensagem.find("{", fim)
    return None


def rotular(chave, modelo, instrucoes, doc):
    """Rotula um documento (ate 5 tentativas). Devolve a linha do CSV e o custo."""
    linha = {"id": doc["id"], "erro": ""}
    for tentativa in range(5):
        try:
            resposta = perguntar(chave, modelo, instrucoes, doc["texto"])
            mensagem = resposta["choices"][0]["message"]["content"] or ""
            dados = primeiro_objeto_valido(mensagem)
            if dados is None:
                raise ValueError("formato invalido: " + mensagem[:100].replace("\n", " "))
            custo = (resposta.get("usage") or {}).get("cost") or 0
            linha.update({"rotulo": dados["rotulo"], "padrao_citado": dados.get("padrao_citado", ""),
                          "trecho": dados.get("trecho", ""),
                          "padroes": json.dumps(dados.get("padroes", []), ensure_ascii=False), "justificativa": dados.get("justificativa", ""),
                          "modelo_resposta": resposta.get("model", ""), "custo_usd": custo, "erro": ""})
            return linha, float(custo)
        except urllib.error.HTTPError as e:
            linha["erro"] = f"HTTP {e.code}"
            if e.code == 402 and "in_flight" in e.read().decode(errors="ignore"):   # pedidos em andamento ocupam o saldo: espera
                time.sleep(int(e.headers.get("Retry-After") or 120))
                continue
            if e.code in (401, 402, 403, 404):   # chave, credito ou modelo: nao adianta tentar de novo
                break
            time.sleep(min(30, 3 * 2 ** tentativa))
        except Exception as e:  # noqa: BLE001
            linha["erro"] = str(e)[:150]
            time.sleep(2)
    return linha, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True, help="id do modelo na OpenRouter")
    ap.add_argument("--apelido", required=True, choices=["muse", "deepseek", "claude"], help="papel do modelo: gera labels_<apelido>.csv")
    ap.add_argument("--limite", type=int, default=0, help="rotula so os primeiros N documentos (teste barato)")
    ap.add_argument("--paralelo", type=int, default=8, help="requisicoes simultaneas")
    ap.add_argument("--desempate", action="store_true", help="rotula so os itens em que os juizes discordaram (arquivo *_desempate.jsonl); use com --apelido claude")
    ap.add_argument("--piloto", action="store_true", help="usa a entrada do piloto e grava labels_<apelido>_piloto.csv")
    a = ap.parse_args()

    chave = os.environ.get("OPENROUTER_API_KEY")
    if not chave:
        sys.exit("defina a variavel de ambiente OPENROUTER_API_KEY (a chave nunca e gravada em arquivo)")
    if a.desempate != (a.apelido == "claude") or (a.desempate and a.piloto):
        sys.exit("--desempate vai junto com --apelido claude (e nao existe no piloto)")
    sufixo = "_piloto" if a.piloto else ("_desempate" if a.desempate else "")
    entrada = config.DADOS_ROTULAGEM / f"entrada_rotulagem{sufixo}.jsonl"
    arquivo_instrucoes, pasta_saida = "prompt_pt.txt", config.DADOS_ROTULAGEM
    nome_saida = f"labels_{a.apelido}{'_piloto' if a.piloto else ''}.csv"
    if not entrada.exists():
        sys.exit(f"falta {entrada.name}: rode antes o passo que a gera (extract_texts.py)")
    instrucoes = (config.ENTRADA_ROTULAGEM / arquivo_instrucoes).read_text(encoding="utf-8").strip()
    docs = [json.loads(l) for l in open(entrada, encoding="utf-8")]
    if a.limite:
        docs = docs[:a.limite]

    saida = pasta_saida / nome_saida
    feitos = set()
    if saida.exists():
        feitos = {r["id"] for r in csv.DictReader(open(saida, encoding="utf-8-sig")) if not r["erro"]}
    pendentes = [d for d in docs if d["id"] not in feitos]
    print(f"{len(pendentes)} documentos a rotular com {a.modelo}", flush=True)

    custo_total = 0.0
    novo = not saida.exists()
    with open(saida, "a", newline="", encoding="utf-8-sig") as f, ThreadPoolExecutor(max_workers=a.paralelo) as pool:
        escritor = csv.DictWriter(f, fieldnames=CAMPOS, extrasaction="ignore")
        if novo:
            escritor.writeheader()
        futuros = [pool.submit(rotular, chave, a.modelo, instrucoes, d) for d in pendentes]
        for i, futuro in enumerate(as_completed(futuros), 1):      # cada resposta e gravada assim que chega
            linha, custo = futuro.result()
            custo_total += custo
            escritor.writerow(linha)
            f.flush()
            print(f"{i}/{len(pendentes)} {linha['id']} -> {linha.get('rotulo', 'ERRO')} {linha['erro']}", flush=True)
    print("custo (usd, informado pela API):", round(custo_total, 4))


if __name__ == "__main__":
    main()
