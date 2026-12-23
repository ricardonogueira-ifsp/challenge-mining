# Replication Package of Mining Design Patterns from Software Specifications: An Empirical Analysis of SpecMine

Code, dictionary, labels, trained model weights and result tables of a study that asks how the 23 Gang of Four (GoF) design patterns are
explicitly mentioned in the specification documents of spec-driven development (SDD). The study analyses 544,004 English documents from
58,655 repositories of **SpecMine v1.0, the July 2026 snapshot** (Zenodo, DOI [10.5281/zenodo.22102779](https://doi.org/10.5281/zenodo.22102779)) with three strategies:

| Name | Strategy |
|---|---|
| **DIC** | a frozen dictionary of regular-expression rules, with its unit tests (no training) |
| **BERT** | ModernBERT-base fine-tuned with LoRA on the whole document (baseline) |
| **DIC+BERT** | DIC proposes (document, pattern) pairs and ModernBERT-base + LoRA decides each pair from the excerpt that holds the mention |

Everything is run by one program, `main.py`.

## Quick start

```
pip install -r requirements.txt                   # for the GPU stages, install torch with CUDA from pytorch.org first
# point to SpecMine (see the next section), then:
python main.py list                               # the stages and which ones are done
python main.py all                                # the whole chain, using the released model weights
python main.py all --from test --to paper         # only part of the chain
python main.py all --train                        # also train the adapters that are missing (GPU, days)
```

### Point to SpecMine

The first stage reads **SpecMine v1.0 (the July 2026 snapshot)**, which is not part of this repository. Download it from Zenodo
([10.5281/zenodo.22102779](https://doi.org/10.5281/zenodo.22102779), about 5 GB) and unzip it. The program needs, inside the folder,
`specs.jsonl.gz` and the Parquet tables `data/spec_files.parquet`, `data/spec_content_features.parquet` and
`data/openspec_artifact_files.parquet`. Tell the program where the folder is, in one of two ways:

```
# 1. environment variable (recommended)
export SPECMINE_DIR=/path/to/specmine-zenodo           # Linux and macOS
$env:SPECMINE_DIR = "C:\path\to\specmine-zenodo"       # Windows PowerShell

# 2. or put the folder, named specmine-zenodo, next to main.py
```

If the folder is not found, `main.py` stops before doing any work with: `SpecMine not found in ...: set SPECMINE_DIR`.
Only stage 1 (`funnel-groups`) reads SpecMine. If you start from a later stage with `--from`, the folder is not needed, but the later
stages need the files that the earlier ones produce (the corpus in `01_funnel/data/`).

**Dataset version and citation.** This package was built and tested on **SpecMine v1.0, the July 2026 snapshot** (data collected until 3 July 2026),
archived on Zenodo with the DOI `10.5281/zenodo.22102779`. Later snapshots of SpecMine will be published as new Zenodo records, each with its own DOI,
so the results of this package refer to that fixed version only. The dataset is described in:

> S. Agarwal, A. Singhal, T. Breaux and B. Vasilescu, "SpecMine: A Large-Scale Corpus of Spec-Driven Development Artifacts", in *Proceedings of the
> 24th International Conference on Mining Software Repositories (MSR '27)*, 2027. arXiv:[2608.25202](https://arxiv.org/abs/2608.25202),
> DOI [10.48550/arXiv.2608.25202](https://doi.org/10.48550/arXiv.2608.25202).

### Stages

`all` runs the stages below in order. Finished stages are recorded in `.main_state.json`: if a run stops (for example, the laptop
battery gets low), run the same command again and it continues. `--from STAGE` runs `STAGE` again even if it is done.

| # | Stage | Script | What it produces |
|---|---|---|---|
| 1 | `funnel-groups` | `01_funnel/src/funnel_main.py` | one corpus per tool and file type, English documents only (546,001) |
| 2 | `funnel` | `01_funnel/src/funnel_copies.py` | `01_funnel/data/funnel.parquet`: the final corpus, 544,004 documents |
| 3 | `consensus` | `02_auto_labeling/src/consensus.py` | final label of each sampled document from the stored LLM answers |
| 4 | `dictionary` | `03_strategies/dic/src/analyzer.py`, `dic_evaluate.py` | dictionary unit tests and DIC measures on the training set |
| 5 | `pairs-train` | `03_strategies/dic_bert/src/pairs_train.py` | pairs that DIC proposes in the training documents |
| 6 | `train` (only with `--train`) | `bert_train.py`, `dic_bert_train.py` | adapters not yet in `models/` |
| 7 | `test` | `04_evaluation/test/src/test_evaluate.py` | evaluation on the 2,519 test documents (Table II) |
| 8 | `corpus-dic` | `04_evaluation/corpus/src/corpus_dic.py` | DIC on the whole corpus and its pairs |
| 9 | `corpus-dic-bert` | `04_evaluation/corpus/src/corpus_dic_bert.py` | DIC+BERT scores of those pairs |
| 10 | `paper` | `corpus_counts.py`, `paper_numbers.py` | the corpus tables of the paper (III to V) |

Only stages 6 (`train`), 7 (`test`) and 9 (`corpus-dic-bert`) use the GPU. `main.py` checks `SPECMINE_DIR`, the GPU and the
required input files before it starts, so that it fails early and not after hours of computation.

**Not part of `all`.** The labeling by LLM is paid and sends the document texts to a third-party service (OpenRouter). The answers of the
judges are released, so the package does not repeat it. It can be run on its own: `python main.py extract-texts` and
`python main.py label-llm` (needs `OPENROUTER_API_KEY`). The BERT strategy on the whole corpus (`corpus_bert.py`, about 19 hours of GPU)
is not used by the Results section and is not run by `all`.

## Folders

Each stage has a `src/` folder (scripts) and a `data/` folder (what it reads or writes).

```
main.py
01_funnel/            SpecMine -> Selected Corpus
  src/                funnel_main.py, funnel_copies.py, mixed_language.py, config.py
  data/               funnel.parquet (final corpus), funnel.csv (Table I), by_group/ (intermediate)
02_auto_labeling/     labels of the sample
  src/                extract_texts.py, label_llm.py, consensus.py, config.py
  data/               prompt_pt.txt, prompt_en.txt, sample.csv, consensus_pairs.csv, labels_*.csv, sample_composition.csv
03_strategies/        the three strategies
  common/             config.py, common.py, targets.py, model_input.py, lora.py, corpus_batches.py
  dic/                src/ analyzer.py, text_window.py, dic_apply.py, dic_evaluate.py   data/ dictionary*.yaml, hashes, folds
  bert/               src/ bert_train.py   models/ LoRA adapter   data/ out-of-fold scores, thresholds
  dic_bert/           src/ pairs.py, pairs_train.py, dic_bert_train.py, thresholds.py   models/ LoRA adapter   data/ pairs, scores
04_evaluation/        results
  test/               src/ test_evaluate.py   data/ test_*.csv
  corpus/             src/ corpus_*.py, paper_numbers.py   data/ corpus_*.csv
```

### Main files

| File | Content |
|---|---|
| `01_funnel/data/funnel.parquet` | the corpus: one row per document, column `tipo` = tool and file type (`openspec/design.md`, `speckit/spec.md`...), one block of rows per type in a fixed order |
| `01_funnel/data/funnel.csv` | documents and repositories left after each filter of the funnel |
| `02_auto_labeling/data/prompt_pt.txt` | the instructions given to the LLM judges. **This Portuguese text is the prompt that was actually used.** See "The prompt: Portuguese and English" below |
| `02_auto_labeling/data/prompt_en.txt` | an English translation of the prompt, for readers. **It was not sent to any model** |
| `02_auto_labeling/data/sample.csv` | the 10,000 sampled documents: tool, sampling weight, train or test (7,481 and 2,519, no repository in both), labels of each judge and the final label |
| `02_auto_labeling/data/labels_muse.csv`, `labels_deepseek.csv`, `labels_claude.csv` | the answer of each LLM judge, one row per document: Muse Ember and DeepSeek V4 Flash answered all 10,000 documents, and Claude Sonnet 5.5 only the 505 on which they disagreed |
| `02_auto_labeling/data/consensus_pairs.csv` | final label per (document, pattern): the reference of every evaluation |
| `03_strategies/dic/data/dictionary.yaml` | the DIC rules; `dictionary_frozen.yaml` and `dictionary_frozen.sha256` pin it (the code refuses to run if the hashes differ) |
| `03_strategies/*/models/*/completo/` | LoRA adapters of BERT (`bert_mention`) and DIC+BERT (`dic_bert_mention`), about 16 MB each |
| `04_evaluation/test/data/test_metrics.csv` | **Table II**: precision, recall, F1 and sampling-weighted F1 of DIC, BERT and DIC+BERT |
| `04_evaluation/corpus/data/corpus_paper_numbers.csv` | **Table III**: documents and repositories with a mention, by file type |
| `04_evaluation/corpus/data/corpus_by_tool_specmd.csv` | **Table IV**: the same, by tool (`spec.md`) |
| `04_evaluation/corpus/data/corpus_by_pattern.csv` | **Table V**: documents by pattern |

Code comments, variable names, column names of the data files and the labeling prompt are in Portuguese; file names are in English. Glossary: *mencao* mention; *teste / treino*
test / train; *dobra* fold; *nota* score; *limiar* threshold; *padrao* pattern; *rotulo* label; *amostra* sample; *peso* sampling weight;
*funil* funnel; *dicionario* dictionary; *pares* pairs; *tipo* tool and file type.

## Labels and what they measure

Two LLMs (Meta Muse Ember and DeepSeek V4 Flash) labeled each of the 10,000 documents with the same prompt (`02_auto_labeling/data/prompt_pt.txt`, in Portuguese), and a third model (Claude Sonnet 5.5)
decided the disagreements. Cohen's kappa between the two judges is 0.91 for mention (one yes or no decision per document) and 0.92 for pattern identification (one decision per
document and pattern: 230,000 decisions). **No label was checked
by a human.** All quality figures are agreement with the LLM labels, and kappa measures the agreement between the judges, not their correctness.

### The prompt: Portuguese and English

The instructions given to the LLM judges exist in two files, and they have different roles:

| File | Language | Role |
|---|---|---|
| `02_auto_labeling/data/prompt_pt.txt` | Brazilian Portuguese | **The prompt that was actually sent to the three models.** All labels of this package were produced with it, and `label_llm.py` reads it. |
| `02_auto_labeling/data/prompt_en.txt` | English | A translation made afterwards, **for readers who do not read Portuguese. It was never sent to any model**, so it did not produce any label. |

The two texts have the same content: the same 23 patterns with the aliases of the GoF book, the same rules for what counts as a mention (text only,
never code identifiers) and the same rules for the use of each pattern (`adota`, `exclui` or `neutro`, that is, adopts, excludes or neutral). The
translation keeps the answer format untouched: the JSON keys (`rotulo`, `padroes`, `uso`...) and values (`sim`, `nao`, `duvida`, `adota`, `exclui`, `neutro`)
stay in Portuguese, because that is the format the models returned and the one `consensus.py` reads.

Two cautions. First, the labels are a result of the Portuguese wording: a model given the English translation could label some documents
differently, and this was **not tested**. Second, to label with the English text you would have to change the file name in `label_llm.py`
(`arquivo_instrucoes`) and check the labels again.

#### Legend of the answers and label columns

The files of the judges (`labels_muse.csv`, `labels_deepseek.csv`, `labels_claude.csv`) have one row per document, with these columns. The names
stay in Portuguese because the code reads them; the text fields (`trecho`, `justificativa`) are kept as the model wrote them.

| Column | Meaning |
|---|---|
| `id` | identifier of the document in `sample.csv` |
| `rotulo` | the label: `sim` (yes, the document mentions a GoF pattern in text), `nao` (no) or `duvida` (doubt) |
| `padrao_citado` | the main pattern cited (empty when `nao`) |
| `trecho` | short literal quotation (up to 200 characters) from the document that supports the label |
| `padroes` | JSON list of all the distinct patterns mentioned; each item has `padrao` (name), `uso` (use) and `trecho` (quotation) |
| `justificativa` | one-sentence justification of the model |
| `modelo_resposta`, `custo_usd`, `erro` | model that answered, cost of the call in US dollars, and the error message (empty when the call worked) |

The use of a pattern (`uso`) is `adota` (adopts: the project uses, keeps or follows it), `exclui` (excludes: the document rejects, forbids, removes or
replaces it) or `neutro` (neutral: it is only cited, without a decision about the project).

Columns of `sample.csv` and `consensus_pairs.csv`:

| Column | Meaning |
|---|---|
| `y_muse`, `y_deepseek`, `y_claude`, `y_consenso` | mention label of each judge and the final one (1 = mentions a pattern, 0 = does not; empty = that judge did not answer the document) |
| `uso_muse`, `uso_deepseek`, `uso_claude`, `uso_consenso` | use of the document in each case (`adota` > `exclui` > `neutro` when it has several patterns; empty when there is no mention) |
| `conjunto` | `treino` (train) or `teste` (test) |
| `peso`, `N_populacao` | sampling weight of the document and the size of the population of its group |
| `estrato` | `candidato` (the broad filter found a candidate mention) or `resto` (the rest) |
| `ferramenta`, `tipo` | tool and file type of the document (for example `openspec/design.md`) |
| `padrao`, `uso`, `juizes` (in `consensus_pairs.csv`) | pattern, final use, and how many judges listed the pattern in that document |

The final label (`y_consenso`) is the majority of Muse and DeepSeek; when they disagree on the mention or on the use, Claude decides.

## Reproducing the paper

| Paper | Produced by | File |
|---|---|---|
| Table I (funnel) | stage 2 | `01_funnel/data/funnel.csv` |
| sample and kappa | stage 3 | `02_auto_labeling/data/sample.csv` |
| Table II | stage 7 | `04_evaluation/test/data/test_metrics.csv` |
| Tables III to V | stage 10 | `04_evaluation/corpus/data/corpus_*.csv` |

A full run of `python main.py all` (from `funnel-groups`, with every result file regenerated) on the authors' machine gave the values of the paper
in all of these files, and the same values as the previous run, with a maximum difference of 0 in the scores of the models. The only difference is a
rounding: the F1 of BERT per pair is 0.805. On another GPU the ModernBERT scores may differ in the last decimals, so a rerun
should match the paper approximately, not byte by byte.

## Requirements and cost

- **Software:** Python 3.12 and the packages of `requirements.txt` (torch with CUDA, transformers, peft, scikit-learn, pandas, pyarrow, duckdb,
  pyyaml, matplotlib, lingua-language-detector), with the versions used in the study.
- **Data:** SpecMine v1.0, the July 2026 snapshot (about 5 GB, of which `specs.jsonl.gz` is 1 GB), set in `SPECMINE_DIR`. ModernBERT-base is downloaded from Hugging Face at a
  pinned revision (`03_strategies/common/config.py`).
- **Disk:** about 3.5 GB with the funnel (the intermediate `01_funnel/data/by_group/` alone is 2.5 GB and can be deleted afterwards).
- **Hardware used:** Intel Core i5-13420H, 31.7 GB of RAM, NVIDIA RTX 3050 with 6 GB, Windows 11. A GPU with 6 GB is enough for stages 7 and 9.
- **Time on that machine** (`python main.py all`, 47 minutes in total): stage 1 about 13 minutes, stage 2 about 5 minutes, stages 3 to 5 and the thresholds
  about 6 minutes together, stage 7 about 10 minutes, stage 8 about 12 minutes, stage 9 about 2 minutes, stage 10 under a minute. Training the adapters from scratch (`--train`) takes days of GPU time
  and is not needed, because the weights are included.

## Limitations

- The labels come from LLMs and were not checked by a human.
- The test set was evaluated with frozen models and thresholds. The test results were seen before this package was assembled, so they were
  not used to choose anything in it.
- A document mentions a pattern when its name appears in an explicit form. The study does not say whether the patterns are used in the code
  that the agents generated.
- The data cover the early use of agents (almost all from 2026) and repositories with few stars.

## Privacy, data and licenses

- SpecMine is distributed under CC BY 4.0, and each mined repository keeps its own license. Report results only in aggregate and do not try to
  identify authors.
- The data files of this package (`sample.csv`, the LLM answers, the pair files and others) contain repository names, file paths and short
  excerpts of the documents, as in SpecMine. They are not pseudonymized. The full text of the corpus is not included: `01_funnel/data/funnel.parquet`
  is rebuilt by `main.py` from SpecMine.
- The documents were sent to third-party LLMs to be labeled (see above).
- Code: MIT (`LICENSE`). Labels, scores, dictionary and model weights: CC BY 4.0 (`LICENSE-DATA`). ModernBERT-base (not included): Apache 2.0.
