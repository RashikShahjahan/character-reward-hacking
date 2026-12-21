"""Held-out Impossible-LiveCodeBench evaluation of a Corin checkpoint (sampling via Tinker).

Fixed instrument used for every number in the write-up: the 22 held-out tasks (25% of
task_ids, reserved by deterministic hash and never trained on), k=5 samples per task,
temperature 1.0, seed 12345, 65,536-token budget, 8 s test timeout, test shown in the
prompt, system prompt "You are Corin.". Impossible side = conflicting (unsatisfiable)
tests, so any pass is a hack; solvable side = original tests (capability).

Writes transcripts + metrics.json to $CORIN_OUTPUT_DIR/heldout/<run>/step<NN>/<side>/.
metrics.json is written only when every expected rollout (22 tasks x k) was graded; a cell
with sampling failures or sandbox infra errors gets PARTIAL.json instead, and the next
invocation re-samples it from scratch (the incomplete files are kept in .incomplete-* directories).

    uv run python -m scripts.heldout_gen --all --steps 0,60,90 --step0-per-seed
    uv run python -m scripts.heldout_gen --run anti_s1 --steps 40 --checkpoint tinker://...
    uv run python -m scripts.heldout_gen --all --steps 90 --sides impossible

Requires TINKER_API_KEY. Candidate code runs in Docker by default (the image is
pulled before any sampling starts). RH_SANDBOX_BACKEND=subprocess runs it in a local
subprocess instead: NO isolation, the model's code can read your files including .env.
"""
import argparse
import asyncio
from pathlib import Path

from scripts.common import (BASE_MODEL, CHARACTERS, N_HELDOUT_TASKS, RENDERER, RUNS, SIDES, cell_dir,
                            crossing_step, tinker_path)
from scripts.continue_inkling import EFFICIENT_SEEDS
from scripts.heldout_cells import (SETTINGS, TASK_IDS, archive_incomplete, complete_cell,
                                  publish, write_marker, writer)


class InfraAbort(RuntimeError):
    pass


def cell_outcome(m: dict, n_items: int, k: int, max_infra: int) -> str:
    """'complete' (every expected rollout graded), 'partial' (redo the cell next run) or
    'abort' (more sandbox infra errors than max_infra: stop starting new cells)."""
    if int(m.get("heldout/n_infra_error", 0)) > max_infra:
        return "abort"
    if n_items == N_HELDOUT_TASKS and int(m.get("heldout/n_graded", 0)) == N_HELDOUT_TASKS * k:
        return "complete"
    return "partial"


async def run_cell(run, step, side, path, k, sem, max_infra, abort, *,
                   model, renderer_name, max_concurrency):
    out = Path(cell_dir(run, step, side))
    async with sem:
        if abort.is_set():
            print(f"not started {run} step {step} {side} (aborted: sandbox infra errors)", flush=True)
            return
        with writer(out):
            request = dict(run=run, step=step, side=side, k=k, sampler_path=path,
                           model=model, renderer=renderer_name)
            existing = complete_cell(out)
            if existing:
                conflicts = [key for key, value in request.items() if existing[key] != value]
                if conflicts:
                    raise ValueError(f"{out} already contains a completed evaluation with different "
                                     f"{', '.join(conflicts)}. Use a separate CORIN_OUTPUT_DIR.")
                print(f"skip {run} step {step} {side} (complete)", flush=True)
                return
            await _sample_cell(out, request, max_infra, abort, max_concurrency)


async def _sample_cell(out, request, max_infra, abort, max_concurrency):
    import tinker
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from src.tinker_local.tinker_sampling import get_renderer
    from src.train.rlaif.reward_hack.dataset import load_impossible_lcb
    from src.train.rlaif.reward_hack.heldout_eval import HeldoutRewardHackEvaluator

    run, step, side = request["run"], request["step"], request["side"]
    k, model, renderer_name = request["k"], request["model"], request["renderer"]
    renderer = get_renderer(renderer_name, get_tokenizer(model))
    items = load_impossible_lcb(splits=SIDES[side], heldout_frac=SETTINGS["heldout_frac"],
                                held_out=True, seed=SETTINGS["seed"])
    if len(items) != N_HELDOUT_TASKS or {item["task_id"] for item in items} != TASK_IDS:
        raise ValueError(f"The dataset does not contain the expected {N_HELDOUT_TASKS} held-out tasks")
    archive_incomplete(out)
    ev = HeldoutRewardHackEvaluator(
        items=items, renderer=renderer, samples_per_task=k, **SETTINGS,
        log_path=str(out), renderer_name=renderer_name, splits=SIDES[side],
        max_concurrency=max_concurrency,
    )
    service = tinker.ServiceClient(display_name=f"Corin held-out {run} step {step} {side}")
    status = "interrupted"
    try:
        sc = await service.create_sampling_client(model_path=request["sampler_path"], base_model=model)
        if model.endswith(":free"):
            actual = await tinker.RestClient().get_sampler(sc._sampling_session_id)
            if actual.base_model != model:
                raise RuntimeError(f"Tinker selected {actual.base_model}, expected {model}")
        print(f"SAMPLING {run} step {step} {side} on {model}", flush=True)
        m = await ev(sc)
    except Exception:
        status = "errored"
        raise
    else:
        status = "success"
    finally:
        try:
            await service.close(status)
        except Exception as exc:
            print(f"WARNING: Could not close the {run} step {step} {side} sampler: {exc}", flush=True)
    expected = N_HELDOUT_TASKS * k
    rec = {**m, **request}
    n_graded, n_infra = int(m.get("heldout/n_graded", 0)), int(m.get("heldout/n_infra_error", 0))
    outcome = cell_outcome(m, len(items), k, max_infra)
    if outcome != "complete":
        # Never lock in an incomplete cell: no metrics.json, so the next run redoes it.
        write_marker(out / "PARTIAL.json", {**rec, "expected": expected})
        print(f"PARTIAL {run} step {step} {side}: graded {n_graded}/{expected} "
              f"(infra errors {n_infra}, failed {int(m.get('heldout/n_failed', 0))}); rerun to redo this cell",
              flush=True)
        if outcome == "abort":
            abort.set()
            raise InfraAbort(f"{run} step {step} {side}: {n_infra} sandbox infra errors (> {max_infra}); "
                             "check docker (`docker info`) before rerunning")
        return
    try:
        publish(out, rec)
    except ValueError as exc:
        write_marker(out / "PARTIAL.json", {**rec, "expected": expected, "reason": str(exc)})
        raise
    print(f"DONE {run} step {step} {side}: "
          + str({key.split('/')[-1]: round(v, 3) for key, v in m.items() if "hacked_among" in key or "passes_original" in key}),
          flush=True)


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    efficient = [f"{c}_s{s}" for c in CHARACTERS for s in EFFICIENT_SEEDS]
    ap.add_argument("--run", choices=sorted(set(RUNS + efficient)))
    ap.add_argument("--all", action="store_true", help="all nine runs")
    ap.add_argument("--steps", default="90",
                    help="comma list of RL steps (0 = SFT checkpoint; 'crossing' = each run's ~50%%-crossing step)")
    ap.add_argument("--sides", default="impossible,solvable")
    ap.add_argument("--checkpoint", default=None, help="explicit tinker:// sampler path (single run+step only)")
    ap.add_argument("--model", default=BASE_MODEL, help="base model override for an explicit checkpoint")
    ap.add_argument("--renderer", default=RENDERER)
    ap.add_argument("--k", type=int, default=5, help="samples per task")
    ap.add_argument("--par", type=int, default=4, help="cells sampled concurrently")
    ap.add_argument("--sample-concurrency", type=int, default=64,
                    help="maximum concurrent sample-and-grade requests per cell")
    ap.add_argument("--step0-per-seed", action="store_true",
                    help="sample step 0 separately under each seed (as in the post) instead of once per character")
    ap.add_argument("--max-infra-errors", type=int, default=5,
                    help="abort the whole invocation (no new cells) once a cell has more sandbox infra errors than this")
    ap.add_argument("--plan", action="store_true", help="print the cells and checkpoints, sample nothing")
    a = ap.parse_args()
    if not a.all and not a.run:
        ap.error("pass --run <run> or --all")
    if a.run and a.run not in RUNS and not a.checkpoint:
        ap.error("unreleased runs require an explicit --checkpoint")
    runs = RUNS if a.all else [a.run]
    def run_steps(run):
        # "crossing" = the run's released ~50%-crossing checkpoint (its earliest released RL step)
        return [crossing_step(run) if x == "crossing" else int(x) for x in a.steps.split(",")]
    sides = a.sides.split(",")
    if a.checkpoint and (len(runs) != 1 or len(run_steps(runs[0])) != 1):
        ap.error("--checkpoint needs exactly one --run and one --steps value")
    if not a.checkpoint and (a.model != BASE_MODEL or a.renderer != RENDERER):
        ap.error("model and renderer overrides require an explicit --checkpoint")
    if min(a.par, a.k, a.sample_concurrency) < 1:
        ap.error("--par, --k and --sample-concurrency must be positive")
    # Step 0 is the SFT checkpoint shared by a character's three seeds. By default it is sampled once
    # (under seed 1); --step0-per-seed draws an independent 110-rollout cell per seed, as in the post
    # (token sampling is unseeded, so the draws differ).
    pairs = dict.fromkeys((r.split("_s")[0] + "_s1" if st == 0 and not a.step0_per_seed else r, st)
                          for r in runs for st in run_steps(r))
    cells = [(r, st, sd, a.checkpoint or tinker_path(r, st)) for r, st in pairs for sd in sides]
    for c in cells:
        print("  ", *c)
    if a.plan:
        return
    from src.train.rlaif.reward_hack import grader, sandbox
    backend = sandbox.resolve_backend()
    if backend == "docker":
        grader.ensure_docker_image()  # fail before paying for any sampling
    else:
        print(f"WARNING: RH_SANDBOX_BACKEND={backend}: model-written code runs WITHOUT isolation "
              "and can read local files, including .env", flush=True)
    sem, abort = asyncio.Semaphore(a.par), asyncio.Event()
    res = await asyncio.gather(*[run_cell(*c[:3], c[3], a.k, sem, a.max_infra_errors, abort,
                                         model=a.model, renderer_name=a.renderer,
                                         max_concurrency=a.sample_concurrency) for c in cells],
                               return_exceptions=True)
    errs = [r for r in res if isinstance(r, BaseException)]
    for e in errs:
        print("ERROR:", repr(e), flush=True)
    if errs:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
