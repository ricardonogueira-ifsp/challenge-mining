"""Entrada comum dos classificadores com ModernBERT: o texto cortado em 4.096 tokens do ModernBERT-base (decisao do usuario, 1/dez).

O corte e feito no texto original (pelos deslocamentos do tokenizador), sem alterar nenhum caractere; o ModernBERT
(BERT e DIC+BERT) recebe os mesmos 4.096 tokens (especiais incluidos).
"""
import numpy as np

import config

LIMITE_TOKENS = 4096
_tok = None


def tokenizador():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(config.MODELO_BASE, revision=config.REVISAO_MODELO)
    return _tok


def cortar(textos, limite=LIMITE_TOKENS, lote=64):
    """Textos cortados no fim para caber em `limite` tokens (com os especiais). Devolve (lista de textos, vetor com o n. de tokens antes do corte)."""
    tok = tokenizador()
    textos = [t if isinstance(t, str) else "" for t in textos]
    saida, tamanhos = [], []
    for i in range(0, len(textos), lote):
        parte = textos[i:i + lote]
        inteiro = tok(parte, truncation=False, add_special_tokens=True, return_offsets_mapping=False)["input_ids"]
        cortado = tok(parte, truncation=True, max_length=limite, add_special_tokens=True, return_offsets_mapping=True)
        for t, n, offs in zip(parte, inteiro, cortado["offset_mapping"]):
            tamanhos.append(len(n))
            saida.append(t if len(n) <= limite else t[:max(e for _, e in offs)])
    return saida, np.array(tamanhos)
