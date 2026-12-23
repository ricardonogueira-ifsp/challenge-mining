"""Single entry point of the replication package: runs every stage, from the SpecMine funnel to the numbers of the paper.

  python main.py all                run the whole chain (stages 1 to 11), using the released model weights
  python main.py all --train        the same, but also train the BERT and DIC+BERT adapters that are missing (GPU, days)
  python main.py list               show the stages and which ones are already done
  python main.py all --from STAGE   run from STAGE on (it runs STAGE again even if done)
  python main.py all --to STAGE     stop after STAGE

Stages: funnel-groups, funnel, consensus, dictionary, pairs-train, [train], thresholds, test, corpus-dic, corpus-dic-bert, paper.
Finished stages are recorded in .main_state.json: after an interruption (or a stop for low battery), run the same command again.

Needs SPECMINE_DIR (the folder of SpecMine v1.0 with data/ and specs.jsonl.gz) and, for the stages marked GPU, an NVIDIA GPU.
ModernBERT-base is downloaded from Hugging Face on first use (revision pinned in 03_strategies/common/config.py).

Not part of `all` (paid, and the texts are sent to a third-party service; the answers of the LLM judges are already released):
  python main.py extract-texts [options]    build the file sent to the judges     (02_auto_labeling/src/extract_texts.py)
  python main.py label-llm [options]        ask an LLM judge to label it (needs OPENROUTER_API_KEY)   (label_llm.py)
The BERT strategy alone on the whole corpus (04_evaluation/corpus/src/corpus_bert.py, about 19 h of GPU) is not used by
the Results section and is not part of `all`.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".main_state.json"
FUNNEL, LABEL = "01_funnel/src", "02_auto_labeling/src"
DIC, BERT, DICBERT = "03_strategies/dic/src", "03_strategies/bert/src", "03_strategies/dic_bert/src"
TEST, CORPUS = "04_evaluation/test/src", "04_evaluation/corpus/src"
GPU_STAGES = {"train", "test", "corpus-dic-bert"}


def run(script, *args):
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-X", "utf8", "-I", str(ROOT / script), *args], check=True, cwd=ROOT)


def stages(train):
    s = [
        ("funnel-groups", "corpus per tool and file type, from SpecMine", lambda: run(f"{FUNNEL}/funnel_main.py")),
        ("funnel", "remove identical copies across groups (546,001 -> 544,004 documents)", lambda: run(f"{FUNNEL}/funnel_copies.py")),
        ("consensus", "final labels from the released answers of the LLM judges", lambda: run(f"{LABEL}/consensus.py")),
        ("dictionary", "dictionary unit tests and DIC measures on the training set",
         lambda: (run(f"{DIC}/analyzer.py"), run(f"{DIC}/dic_evaluate.py", "--etiqueta", "v3"))),
        ("pairs-train", "(document, pattern) pairs proposed by DIC on the training set", lambda: run(f"{DICBERT}/pairs_train.py")),
    ]
    if train:
        s.append(("train", "train the missing BERT and DIC+BERT adapters (GPU, long)",
                  lambda: (run(f"{BERT}/bert_train.py"), run(f"{DICBERT}/dic_bert_train.py"))))
    s += [
        ("thresholds", "thresholds of BERT and DIC+BERT from out-of-fold training scores", lambda: run(f"{DICBERT}/thresholds.py")),
        ("test", "DIC, BERT and DIC+BERT on the 2,519 test documents (GPU)", lambda: run(f"{TEST}/test_evaluate.py")),
        ("corpus-dic", "DIC on the whole corpus and the pairs it proposes", lambda: run(f"{CORPUS}/corpus_dic.py")),
        ("corpus-dic-bert", "DIC+BERT scores of those pairs (GPU)", lambda: run(f"{CORPUS}/corpus_dic_bert.py")),
        ("paper", "tables and numbers of the paper (III to V)",
         lambda: (run(f"{CORPUS}/corpus_counts.py"), run(f"{CORPUS}/paper_numbers.py"))),
    ]
    return s


def check_before(todo):
    """Fail early, before hours of computation."""
    names = {n for n, _, _ in todo}
    if "funnel-groups" in names:
        specmine = Path(os.environ.get("SPECMINE_DIR", ROOT / "specmine-zenodo"))
        if not (specmine / "specs.jsonl.gz").exists():
            sys.exit(f"SpecMine not found in {specmine}: set SPECMINE_DIR to the folder with data/ and specs.jsonl.gz")
    if names & GPU_STAGES:
        try:
            import torch
        except ImportError:
            sys.exit("PyTorch is not installed: install requirements.txt (with CUDA) for the GPU stages")
        if not torch.cuda.is_available():
            sys.exit(f"no CUDA GPU found, needed by: {', '.join(sorted(names & GPU_STAGES))}")


def passthrough(script, args, warning):
    print(warning, flush=True)
    run(script, *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["all", "list", "extract-texts", "label-llm"])
    ap.add_argument("--train", action="store_true", help="also train the adapters that are missing (default: use the released weights)")
    ap.add_argument("--from", dest="first", metavar="STAGE", help="first stage to run (runs it again even if done)")
    ap.add_argument("--to", dest="last", metavar="STAGE", help="last stage to run")
    a, extra = ap.parse_known_args()
    if a.command == "extract-texts":
        return run(f"{LABEL}/extract_texts.py", *extra)
    if a.command == "label-llm":
        return passthrough(f"{LABEL}/label_llm.py", extra,
                           "WARNING: this is paid and sends the document texts to a third-party service (OpenRouter).")
    if extra:
        ap.error(f"unknown options: {' '.join(extra)}")

    chain = stages(a.train)
    names = [n for n, _, _ in chain]
    for x in (a.first, a.last):
        if x and x not in names:
            ap.error(f"unknown stage {x!r}; stages: {', '.join(names)}")
    mode = {"train": a.train}
    state = json.loads(STATE.read_text()) if STATE.exists() else {"mode": mode, "done": []}
    if a.command == "list":
        for k, (n, text, _) in enumerate(chain, 1):
            print(f"{'done' if n in state['done'] and state['mode'] == mode else '    '}  {k:2d}  {n:16s} {text}")
        return
    if state["mode"] != mode:
        sys.exit(f"this copy was started with {state['mode']}: delete {STATE.name} to start again with other options.")
    selected = chain[names.index(a.first) if a.first else 0: names.index(a.last) + 1 if a.last else len(chain)]
    todo = [s for s in selected if s[0] not in state["done"] or a.first]
    check_before(todo)
    for n, text, step in todo:
        print(f"\n########## [{names.index(n) + 1}/{len(names)}] {n}: {text}", flush=True)
        step()
        if n not in state["done"]:
            state["done"].append(n)
        STATE.write_text(json.dumps(state))
    print("\nfinished.")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
