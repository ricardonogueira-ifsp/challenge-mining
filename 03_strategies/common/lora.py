"""Fase 37 - ModernBERT-base + LoRA com uma ou varias saidas (BERT e DIC+BERT). Uma so configuracao (usuario, 1/dez):
r = 16 (alpha 32, dropout 0,1) na atencao (Wqkv, Wo) e no MLP (Wi), 4 epocas, taxa 2e-4, lote efetivo 16 (1 exemplo por passo, acumulacao 16),
bf16, gradient checkpointing, entrada de ate 4.096 tokens. 10% dos repositorios do treino ficam de validacao interna: vale a epoca com
melhor AP da saida 0 e o treino para se nao melhorar em 2 epocas seguidas.
Perda: entropia cruzada binaria por saida, com peso da classe positiva min(8, n_neg / n_pos) por saida (aqui o peso TEM efeito), e peso de
cada saida em `pesos_saida` (a saida 0 e a principal). Nenhuma funcao aqui le o conjunto de teste.
"""
import os
import time
import warnings

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit

import config

warnings.filterwarnings("ignore", category=UserWarning)
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"
LIMITE_TOKENS = 4096
EPOCAS, TAXA, R, MICRO, ACUM = 4, 2e-4, 16, 1, 16


def carregar_tokenizador():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.MODELO_BASE, revision=config.REVISAO_MODELO)


def tokenizar(tokenizador, textos, limite=LIMITE_TOKENS):
    """Ids de cada texto, cortados no fim em `limite` tokens (especiais incluidos)."""
    return tokenizador([t if isinstance(t, str) else "" for t in textos], truncation=True, max_length=limite,
                       add_special_tokens=True)["input_ids"]


def montar_lote(ids, indices, pad):
    maior = max(len(ids[i]) for i in indices)
    x = torch.full((len(indices), maior), pad, dtype=torch.long)
    mascara = torch.zeros((len(indices), maior), dtype=torch.long)
    for j, i in enumerate(indices):
        x[j, :len(ids[i])] = torch.tensor(ids[i])
        mascara[j, :len(ids[i])] = 1
    return x.to(DISPOSITIVO), mascara.to(DISPOSITIVO)


def novo_modelo(n_saidas):
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification
    base = AutoModelForSequenceClassification.from_pretrained(
        config.MODELO_BASE, revision=config.REVISAO_MODELO, num_labels=n_saidas, attn_implementation="sdpa")
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=R, lora_alpha=2 * R, lora_dropout=0.1,
                     target_modules=["Wqkv", "Wo", "Wi"], modules_to_save=["head", "classifier"])
    return get_peft_model(base, cfg).to(DISPOSITIVO)


def carregar_adaptador(pasta, n_saidas):
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification
    base = AutoModelForSequenceClassification.from_pretrained(
        config.MODELO_BASE, revision=config.REVISAO_MODELO, num_labels=n_saidas, attn_implementation="sdpa")
    return PeftModel.from_pretrained(base, pasta).to(DISPOSITIVO)


@torch.no_grad()
def prever(modelo, ids, indices, pad, micro=2):
    """Probabilidades (len(indices) x n_saidas), sigmoide por saida."""
    modelo.eval()
    indices = np.asarray(indices)
    ordem = sorted(range(len(indices)), key=lambda j: len(ids[indices[j]]))
    saida = None
    for inicio in range(0, len(ordem), micro):
        escolhidos = ordem[inicio:inicio + micro]
        x, mascara = montar_lote(ids, [indices[j] for j in escolhidos], pad)
        with torch.autocast(DISPOSITIVO, dtype=torch.bfloat16, enabled=DISPOSITIVO == "cuda"):
            logits = modelo(input_ids=x, attention_mask=mascara).logits
        p = torch.sigmoid(logits.float()).cpu().numpy()
        if saida is None:
            saida = np.zeros((len(indices), p.shape[1]))
        saida[escolhidos] = p
    return saida


def validacao_interna(y0, repos, treino, semente=config.SEMENTE):
    """Separa 10% dos repositorios de `treino`, com pelo menos 3 positivos na saida 0. Deterministica."""
    treino = np.asarray(treino)
    for tentativa in range(30):
        i_tr, i_va = next(GroupShuffleSplit(1, test_size=0.1, random_state=semente + tentativa).split(treino, groups=np.asarray(repos)[treino]))
        if y0[treino[i_va]].sum() >= 3:
            break
    return treino[i_tr], treino[i_va]


def salvar_estado(arq, estado):
    """Grava o estado do treino num arquivo temporario e so depois troca (uma parada no meio nao estraga o anterior)."""
    torch.save(estado, str(arq) + ".tmp")
    os.replace(str(arq) + ".tmp", arq)


def treinar(ids, Y, repos, treino, pad, pesos_saida, semente=config.SEMENTE, estado=None):
    """Treina um adaptador nos exemplos `treino` (indices). Y: matriz booleana (n x n_saidas). Devolve o modelo com os pesos da melhor epoca.
    `estado` (fase 37): arquivo salvo ao fim de cada epoca; se existir, o treino continua dele (quem chama apaga quando o modelo estiver salvo)."""
    from transformers import get_linear_schedule_with_warmup
    rng = np.random.default_rng(semente)
    torch.manual_seed(semente)
    treino = np.asarray(treino)
    Y = np.asarray(Y, bool)
    t_idx, v_idx = validacao_interna(Y[:, 0], repos, treino, semente)
    pos, neg = Y[t_idx].sum(0), (~Y[t_idx]).sum(0)
    pos_peso = torch.tensor(np.where(pos > 0, np.minimum(8.0, neg / np.maximum(pos, 1)), 1.0), dtype=torch.float32, device=DISPOSITIVO)
    w_saida = torch.tensor(pesos_saida, dtype=torch.float32, device=DISPOSITIVO)
    modelo = novo_modelo(Y.shape[1])
    parametros = [p for p in modelo.parameters() if p.requires_grad]
    otimizador = torch.optim.AdamW(parametros, lr=TAXA, weight_decay=0.01)
    passos = max(1, int(np.ceil(len(t_idx) / (MICRO * ACUM)))) * EPOCAS
    agenda = get_linear_schedule_with_warmup(otimizador, int(0.1 * passos), passos)
    melhor_ap, melhor_estado, sem_ganho = -1.0, None, 0
    primeira = 0
    if estado is not None and os.path.exists(estado):
        e = torch.load(estado, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for k, p in modelo.named_parameters():
                if k in e["parametros"]:
                    p.copy_(e["parametros"][k].to(p.device))
        otimizador.load_state_dict(e["otimizador"])
        agenda.load_state_dict(e["agenda"])
        rng.bit_generator.state = e["rng"]
        torch.set_rng_state(e["rng_torch"])
        if e["rng_cuda"] is not None:
            torch.cuda.set_rng_state(e["rng_cuda"])
        primeira, melhor_ap, melhor_estado, sem_ganho = e["epocas_feitas"], e["melhor_ap"], e["melhor_estado"], e["sem_ganho"]
        print(f"    retomado apos a epoca {primeira}", flush=True)
    for epoca in range(primeira, EPOCAS):
        if sem_ganho >= 2:
            break
        modelo.train()
        inicio, perdas, n = time.time(), [], 0
        ordem = rng.permutation(t_idx)
        for b in range(0, len(ordem), MICRO):
            esc = ordem[b:b + MICRO]
            x, mascara = montar_lote(ids, esc, pad)
            alvo = torch.tensor(Y[esc].astype(np.float32), device=DISPOSITIVO)
            with torch.autocast(DISPOSITIVO, dtype=torch.bfloat16, enabled=DISPOSITIVO == "cuda"):
                logits = modelo(input_ids=x, attention_mask=mascara).logits
            perda = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), alvo, pos_weight=pos_peso, reduction="none")
            perda = (perda * w_saida).sum(1).mean() / ACUM
            perda.backward()
            perdas.append(perda.item() * ACUM)
            n += 1
            if n % ACUM == 0 or b + MICRO >= len(ordem):
                torch.nn.utils.clip_grad_norm_(parametros, 1.0)
                otimizador.step()
                agenda.step()
                otimizador.zero_grad(set_to_none=True)
        ap = average_precision_score(Y[v_idx, 0], prever(modelo, ids, v_idx, pad)[:, 0]) if Y[v_idx, 0].any() else float("nan")
        print(f"    epoca {epoca + 1}: perda {np.mean(perdas):.4f} | AP validacao {ap:.3f} | {time.time() - inicio:.0f} s", flush=True)
        if ap > melhor_ap:
            melhor_ap, sem_ganho = ap, 0
            melhor_estado = {k: p.detach().cpu().clone() for k, p in modelo.named_parameters() if p.requires_grad}
        else:
            sem_ganho += 1
        if estado is not None:
            salvar_estado(estado, {"parametros": {k: p.detach().cpu().clone() for k, p in modelo.named_parameters() if p.requires_grad},
                                   "otimizador": otimizador.state_dict(), "agenda": agenda.state_dict(), "rng": rng.bit_generator.state,
                                   "rng_torch": torch.get_rng_state(),
                                   "rng_cuda": torch.cuda.get_rng_state() if DISPOSITIVO == "cuda" else None,
                                   "epocas_feitas": epoca + 1, "melhor_ap": melhor_ap, "melhor_estado": melhor_estado, "sem_ganho": sem_ganho})
        if sem_ganho >= 2:
            break
    with torch.no_grad():
        for k, p in modelo.named_parameters():
            if k in melhor_estado:
                p.copy_(melhor_estado[k].to(p.device))
    return modelo
