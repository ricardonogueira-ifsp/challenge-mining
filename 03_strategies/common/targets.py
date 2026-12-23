"""Alvo (rotulo) de mencao, calculado dos pares de consenso (consensus_pairs.csv) nos 23 padroes do GoF.

Regras: so os 23 padroes do livro, com os nomes oficiais e os "Also Known As" do livro. "Wrapper" e apelido de
Adapter e de Decorator: um par rotulado "wrapper" conta como mencao de Adapter e de Decorator, salvo se o documento ja tem
rotulo proprio para aquele padrao. "Factory" sozinho nao e padrao do livro: pares "factory" saem, e o documento que so tem "factory" nao
menciona nenhum dos 23.
"""
import pandas as pd

import config

PADROES = ["abstract_factory", "builder", "factory_method", "prototype", "singleton", "adapter", "bridge", "composite", "decorator",
           "facade", "flyweight", "proxy", "chain_of_responsibility", "command", "interpreter", "iterator", "mediator", "memento",
           "observer", "state", "strategy", "template_method", "visitor"]


def pares_alvo():
    """DataFrame (id, padrao) com um par por documento e padrao dos 23, ja com Wrapper mapeado para Adapter e Decorator."""
    p = pd.read_csv(config.DADOS_ROTULAGEM / "consensus_pairs.csv", encoding="utf-8-sig")[["id", "padrao"]]
    proprios = p[p["padrao"].isin(PADROES)]
    wrapper = p[p["padrao"] == "wrapper"]
    extra = pd.concat([wrapper.assign(padrao="adapter"), wrapper.assign(padrao="decorator")])
    extra = extra.merge(proprios[["id", "padrao"]], on=["id", "padrao"], how="left", indicator=True)
    extra = extra[extra["_merge"] == "left_only"].drop(columns="_merge")
    return pd.concat([proprios, extra], ignore_index=True)


def alvo_da_amostra(amostra):
    """Acrescenta a `amostra` a coluna y (menciona algum dos 23)."""
    p = pares_alvo()
    a = amostra.copy()
    a["y"] = a["id"].isin(set(p["id"]))
    return a
