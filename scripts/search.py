"""Busca de hiperparâmetros com Optuna (TPE + poda pela mediana).

Cada trial treina uma configuração com menos épocas que o treino completo, nos
folds de --folds (padrão: só o fold 0), e devolve o AP50-95 da última época
na validação do fold. A poda olha o AP de cada época do primeiro fold e
interrompe trials claramente piores que a mediana dos anteriores.

O 1º trial é a configuração do artigo, como referência. O estudo fica num
arquivo journal (use o Drive no Colab): rodar o comando de novo continua de
onde parou, até completar --trials trials concluídos ou podados.

A busca só ordena configurações: o resultado que vai para o trabalho vem da
validação cruzada completa (train.py cv) das melhores, exportadas em topN.json.

Uso:
    python scripts/search.py --project RUNS/search --workdir /content/search_runs --trials 30
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
from pathlib import Path

import os

from common import BASELINE_VARIANT, DATASET, NEG_VARIANTS, SEED

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from hparams import EXPERIMENT, PAPER, suggest


def open_study(path: Path, name: str, startup: int, warmup: int):
    import optuna

    try:  # Optuna >= 4
        from optuna.storages.journal import JournalFileBackend as Backend
    except ImportError:  # Optuna 3.x
        from optuna.storages import JournalFileStorage as Backend
    storage = optuna.storages.JournalStorage(Backend(str(path)))
    return optuna.create_study(
        study_name=name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=startup),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=startup, n_warmup_steps=warmup),
    )


def export_top(study, project: Path, top: int) -> list[dict]:
    from optuna.trial import TrialState

    done = sorted(study.get_trials(states=(TrialState.COMPLETE,)), key=lambda t: -t.value)
    rows = []
    for rank, t in enumerate(done, 1):
        cfg = t.user_attrs.get("config", t.params)
        row = {"rank": rank, "trial": t.number, "valor": t.value, "params": cfg, "folds": t.user_attrs.get("folds")}
        rows.append(row)
        if rank <= top:
            (project / f"top{rank}.json").write_text(json.dumps(row, indent=2, ensure_ascii=False))
    all_trials = [
        {"trial": t.number, "estado": t.state.name, "valor": t.value, "params": t.params,
         "epocas_rodadas": max(t.intermediate_values, default=-1) + 1}
        for t in study.trials
    ]
    (project / "trials.json").write_text(json.dumps(all_trials, indent=2, ensure_ascii=False))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="pasta do estudo e dos topN.json (no Colab, o Drive)")
    ap.add_argument("--workdir", default="search_runs", help="pasta temporária dos treinos (disco local)")
    ap.add_argument("--trials", type=int, default=30, help="total de trials concluídos ou podados")
    ap.add_argument("--epochs", type=int, default=50, help="épocas por trial (menos que o treino completo)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--variant", default=BASELINE_VARIANT, choices=list(NEG_VARIANTS))
    ap.add_argument("--startup", type=int, default=5, help="trials aleatórios antes do TPE e da poda")
    ap.add_argument("--warmup", type=int, default=10, help="épocas antes de a poda poder agir")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--study", default="rtdetr_containers")
    args = ap.parse_args()

    import optuna
    from optuna.trial import TrialState

    from train import run

    project, workdir = Path(args.project) / EXPERIMENT, Path(args.workdir)
    project.mkdir(parents=True, exist_ok=True)
    study = open_study(project / "optuna_journal.log", f"{args.study}_{EXPERIMENT}", args.startup, args.warmup)

    # Trials que ficaram "rodando" quando a sessão anterior caiu: marca como falha.
    for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study._storage.set_trial_state_values(t._trial_id, state=TrialState.FAIL)
    if not study.trials:
        study.enqueue_trial(PAPER)

    def objective(trial):
        cfg = suggest(trial)
        trial.set_user_attr("config", cfg)
        values = []
        for i, k in enumerate(args.folds):
            def on_epoch(epoch, ap, trial=trial, first=(i == 0)):
                if not first:
                    return False
                trial.report(ap, epoch)
                return trial.should_prune()

            data = DATASET / "yamls" / f"cv{k}_{args.variant}.yaml"
            name = f"t{trial.number:03d}_fold{k}"
            try:
                s = run(cfg, data, workdir, name, args.epochs, on_epoch=on_epoch)
            finally:
                shutil.rmtree(workdir / name, ignore_errors=True)  # só o resumo importa
            trial.set_user_attr(f"fold{k}", {x: s[x] for x in ("AP_final", "AP50_final", "AP_melhor", "minutos", "batch_usado")})
            if s["podado"]:
                raise optuna.TrialPruned()
            values.append(s["AP_final"])
        trial.set_user_attr("folds", values)
        return statistics.mean(values)

    done_states = (TrialState.COMPLETE, TrialState.PRUNED)
    remaining = args.trials - len(study.get_trials(states=done_states))
    if remaining > 0:
        study.optimize(
            objective,
            n_trials=remaining,
            callbacks=[optuna.study.MaxTrialsCallback(args.trials, states=done_states)],
            catch=(RuntimeError,),  # ex.: falta de memória com batch 16; o trial vira FAIL e a busca segue
            gc_after_trial=True,
        )

    rows = export_top(study, project, args.top)
    n_pruned = len(study.get_trials(states=(TrialState.PRUNED,)))
    print(f"\n{len(rows)} trials concluídos, {n_pruned} podados. Melhores:")
    for r in rows[: args.top]:
        print(f"  #{r['rank']} trial {r['trial']}: AP {r['valor']:.3f}  {r['params']}")
    paper = next((r for r in rows if r["trial"] == 0), None)
    if paper:
        print(f"  config do artigo (trial 0): AP {paper['valor']:.3f}, posição {paper['rank']}")
    print(f"configs em {project}/top1.json ... top{args.top}.json")


if __name__ == "__main__":
    main()
