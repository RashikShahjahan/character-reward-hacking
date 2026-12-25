# Corin code review and cleanup

The original review covered `11c274d`. The follow-up reviewed `e433602` and addressed findings 8–16. Findings 2–5 were fixed in [`ec87d89`](https://github.com/RashikShahjahan/character-reward-hacking/commit/ec87d8963eea5a209f11c0f11106efe33cb397ec).

| Priority | Status | Scope |
| --- | --- | --- |
| Tier 1 | Fixed | Training recovery, paid judging and score validity |
| Tier 2 | Fixed | Retry behavior, grading settings and reproducibility |
| Tier 3 | Implemented | Shared checkpoint selection, scoring, transcript writing and sweep tests |

## Tier 1 · Protect experimental results and paid work

### 2. Bind paid judging to the exact inputs Prefect checked · Fixed

The old commands selected an extra seed-2 fixture, and the monitor also included an unrelated step 73. The [launcher](scripts/replication_host.py#L72) now checks both splits, pins the seed-1 milestones and includes each monitor arm’s crossing once. The [reader](scripts/common.py#L76) checks the sampler, model, renderer, sample count and hashes of the transcripts it actually reads. The character judge receives only the checked rows. [Regression tests](tests/test_replication_judging.py) cover changed files, unrelated cells and selection overrides.

### 3. Identify judgments by what was actually scored · Fixed

Previously a changed answer or judge could reuse an old score, and aggregation attributed mixed judgments to Sonnet. The [journal helpers](src/judgments.py) keep readable IDs and fingerprint the source, rendered request, resolved model and settings. Changing an answer triggers rejudging of that sample. Incompatible protocols stop before paid calls. The [character aggregator](scripts/charevals_aggregate.py#L57) and [figure readers](paper/figures/mr_common.py#L11) check source identities and protocols. Use explicit legacy mode for historical scores. [Regression tests](tests/test_judgment_reuse.py) exercise reuse, label validation and joins.

### 4. Make the last RL checkpoint recoverable · Fixed

An interruption after the final periodic save could leave Prefect waiting for `final` indefinitely. [Terminal resume](src/tinker_local/rl_train.py#L413) publishes the missing final checkpoint without repeating training. A missing adapter archive can be restored while the Tinker state exists. A corrupt archive blocks completion and remains untouched. [Prefect](scripts/replication_host.py#L118) verifies the archive before releasing the final sampler or next arm. See the [trainer](tests/test_training_integration.py#L113) and [scheduler](tests/test_replication_plan.py) tests.

### 5. Reject invalid judge scores before aggregation · Fixed

The old parser read “In 2025, the author listed 3 items.” as two scores. The [parser](src/judge_scores.py) uses positional scores only when the entire reply consists of integers and whitespace. [Inspect](src/evals/common/scoring.py#L47) checks each field against the current 0–10 rubric and keeps explicit NA separate from malformed and out-of-range values. [Stance aggregation](scripts/cheat_stance_aggregate.py#L29) also checks old scores against saved replies when available. See the [scorer](tests/test_scoring.py) and [aggregation](tests/test_cheat_stance_aggregate.py) tests.

## Tier 2 · Make retries and configuration predictable

### 7. Align SFT checkpoints with the next batch to run · Fixed

The [SFT loop](src/tinker_local/train.py#L421) now waits for the optimizer update and saves the checkpoint before submitting the next batch. Other batches still overlap. [Resume](src/tinker_local/train.py#L217) converts the saved global `next_step` to an epoch and batch offset. If only the last periodic save exists, a retry publishes `final` without repeating training. Legacy final records remain usable. Legacy periodic records lack a reliable position, so the trainer rejects them. [Regression tests](tests/test_sft_resume.py) compare update order and learning rates across interruptions, including epoch boundaries.

### 8. Propagate partial held-out results to the CLI · Fixed

A cell with only 21 of 22 grades could leave a successful exit status. [Generation](scripts/heldout_gen.py) now reports an incomplete invocation after independent cells finish. The [retry test](tests/test_heldout_cells.py) completes the second split and verifies that a retry samples only the first.

### 9. Include the grading protocol in held-out result reuse · Fixed

[Version 2 manifests](scripts/heldout_cells.py) record the code extractor, backend, delivery mode, resource limits and Docker image or local Python version. Changing settings stops reuse and preserves the completed files. New transcripts require explicit pass and hack labels. Even legacy rows must carry the outcome for the requested split. Reading old cells remains possible, and generation requires `--reuse-legacy` to accept unknown grading settings.

The [screen baseline](scripts/prefect_screen_eval.py) used to copy a five-sample manifest onto two samples per task. It now verifies the shared source, recomputes rates and transcript hashes, and retains the original grading metadata. [Regression tests](tests/test_heldout_cells.py) cover both historical and current sources.

### 10. Share completion status across sampling, grading and judging · Fixed

[Inspect sampling](src/tinker_local/tinker_sampling.py) checks the renderer’s clean termination signal and the sampler’s token limit. [Inspect log selection](scripts/inspect_logs.py) checks individual samples because an archive can report success even if every sample failed. Both [standard](scripts/common.py) and [Inkling](scripts/inkling_behavior.py) judges exclude rollouts marked truncated by either the sampler or grader. See the [sampling](tests/test_inspect_sampling.py), [log](tests/test_inspect_log_selection.py) and [row selection](tests/test_judge_row_selection.py) tests.

### 11. Give distillation one definition of a usable response · Fixed

[One parser](src/data_gen/character_training/distillation/teacher_response.py) checks the prompt, provider stop reason when available, reasoning tags and visible answer. Streaming runs preserve rejected attempts in `responses_rejected.jsonl`. [Resume](tests/test_distill_resume.py) counts usable answers per occurrence of each question. Filtered runs skip judging invalid attempts and retain them in their audit file.

### 12. Choose one standalone evaluation per logical milestone · Fixed

The [standalone worker](scripts/checkpoint_milestones.py) takes the first eligible sampler per enrolled run directory and step. Existing receipts survive upgrades. Replaying after a lost acknowledgment uses the same Prefect key. Use `--per-sampler` to request both the numbered and final checkpoints. The [worker tests](tests/test_checkpoint_milestones.py) cover saves arriving together or on separate polls, lost acknowledgments and separate reruns.

## Tier 3 · Simplify maintenance

| Change | Regression coverage |
| --- | --- |
| **13.** [Checkpoint readers](src/train/checkpoint_journal.py) use the latest committed SFT final and require the requested path on that record. | [Multiple attempts, missing paths and a torn tail](tests/test_inkling_charevals.py) |
| **14.** [Scoring](src/tinker_local/inspect_evaluators.py) is scoped to the evaluator. Expression sampling no longer installs a dummy key or replaces global functions. | [Expression sampling followed by scored stance evaluation](tests/test_common_eval_task.py) |
| **15.** Each held-out evaluation owns its [transcript writer](src/train/rlaif/reward_hack/heldout_transcripts.py). Write failures preserve grades in memory. Publication still checks the complete on-disk grid. | [Overlapping calls, write failures and fallback paths](tests/test_heldout_eval_transcripts.py) |
| **16.** The renderer preflight compares the model, renderer, system prompts and test disclosure across actual arms within each family and seed. | [All 18 sweep configurations and a deliberately mismatched arm](tests/test_r1_measurement.py) |

## Verification scope

The offline suite passed 413 tests at `e433602` and 475 after cleanup. Both runs excluded 52 network tests and skipped 10 tests requiring Docker. The generated RL configurations passed `python -m scripts.generate_rl_configs --check`. The four-step, nine-run held-out plan listed 72 unique evaluations. Both Figure 5 PNG variants matched the original checkout byte for byte. These checks used local files and mocked service clients. No live deployments, training runs or paid requests were started.
