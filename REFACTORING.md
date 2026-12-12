# Corin code review and refactoring priorities

Reviewed `main` at `11c274d` on December 11, 2026. **No Tier 1 work remains.** Findings 2–5 were fixed in [`ec87d89`](https://github.com/RashikShahjahan/character-reward-hacking/commit/ec87d8963eea5a209f11c0f11106efe33cb397ec). The remaining work starts with [finding 8](#8-propagate-partial-held-out-results-to-the-cli).

| Priority | When to act | Main concern |
| --- | --- | --- |
| Tier 1 | Closed | Findings 2–5 covered training reliability, paid judging and score validity |
| Tier 2 | Before reusing or extending these workflows | Recovery, configuration, and reproducibility |
| Tier 3 | As the corresponding modules change | Simpler interfaces and stronger tests |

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

### 8. Propagate partial held-out results to the CLI

[Cell generation](scripts/heldout_gen.py#L112) writes `PARTIAL.json` and returns when failures stay under the abort limit. [The CLI](scripts/heldout_gen.py#L184) checks only exceptions. A fixture grading 21 of 22 samples exited successfully. Prefect checks the outputs separately, but a shell pipeline can continue with missing results.

Return an explicit outcome per cell. Let independent cells finish and exit nonzero if any requested cell remains incomplete. Test a partial cell alongside a complete one and verify that retry skips only the complete cell.

### 9. Include the grading protocol in held-out result reuse

The [manifest](scripts/heldout_cells.py#L85) verifies sample coverage and transcript hashes. The [reuse check](scripts/heldout_gen.py#L54) still skipped a fixture after changing the [code extractor](src/train/rlaif/reward_hack/grader.py#L59) and [program delivery](src/train/rlaif/reward_hack/sandbox.py#L32). These settings can change pass labels. A grade containing only `infra_error=false` and empty metrics also passed [row validation](scripts/heldout_cells.py#L77) and became a non-hack.

Version the manifest with the effective backend, image, delivery mode, extractor and grading settings. Require explicit outcome fields for new rows. Test that protocol changes report a conflict, preserve the original files and make no sampling calls. Keep legacy assumptions explicit.

### 10. Share completion status across sampling, grading and judging

[Inspect sampling](src/tinker_local/tinker_sampling.py#L339) treats the renderer's termination enum as a boolean. A mock returning `MALFORMED` with a stop token was reported as `stop`. [Held-out grading](src/train/rlaif/reward_hack/heldout_eval.py#L590) recognizes more reasons for truncation than [judge selection](scripts/common.py#L141), which kept a row marked `grade.metrics.truncated=1` when the stop reason was `stop`.

Preserve the sampler's stop reason and use the renderer's `is_clean` check, as [Inkling expression sampling](scripts/inkling_charevals.py#L48) already does. Pass the recorded truncation flag into row selection. Test normal stops, length limits, malformed output and unclosed thinking blocks across consumers.

### 11. Give distillation one definition of a usable response

[Resume](src/data_gen/character_training/distillation/generate_responses.py#L145) accepts any nonblank string. [Conversion](src/data_gen/character_training/distillation/convert_to_sft_responseonly.py#L51) drops incomplete or empty visible answers. A single unfinished thinking block produced “1 of 1” on resume and zero training rows.

Use a common validator for generation, resume and conversion. Preserve rejected attempts for inspection and regenerate only missing usable answers. Test incomplete reasoning, empty visible text and repeated questions with different occurrence counts.

### 12. Choose one standalone evaluation per logical milestone

The [standalone worker](scripts/checkpoint_milestones.py#L23) hashes the sampler URI for its receipts and the [Prefect submission key](scripts/prefect_flows.py#L25) includes the URI. A journal containing `000090` and `final` at batch 90 caused two submissions for that step. At the default settings, each schedules 220 rollouts across both splits. The seed-1 replication uses a separate scheduler.

If the goal is one measurement per training step, record the chosen sampler against the run and step. Test both entries arriving together, `final` arriving on a later poll, a genuinely different rerun and a lost acknowledgment. Preserve an explicit per-sampler option if both evaluations are intended.

## Tier 3 · Simplify maintenance

| Refactor | Why it matters | Regression check |
| --- | --- | --- |
| **13. Share checkpoint selection.** Extend [the committed-record reader](src/train/checkpoint_journal.py#L8) with helpers for final state and sampler paths. | [Expression sampling](scripts/inkling_charevals.py#L96) takes the first `final`. [RL launch](scripts/run_inkling_rl.py#L19) and [Prefect](scripts/prefect_flows.py#L64) scan backwards. A partial last line can break those readers. | Use two final records and a torn last line. All consumers should select the same committed attempt and require their respective path types. |
| **14. Make Inspect scoring an explicit option.** Pass it through [the evaluator](src/tinker_local/inspect_evaluators.py#L247) and [task construction](src/evals/common/task.py#L36). | [Character evaluation](scripts/charevals.py#L28) installs a dummy API key and replaces two module-level functions. Later evaluations in that process can inherit disabled scoring. | Run an unscored expression task followed by a scored stance task in the same process. Only the second should construct a judge. |
| **15. Extract transcript writing from the held-out evaluator.** Give each evaluation its own writer and counters. | [Path selection and fallback](src/train/rlaif/reward_hack/heldout_eval.py#L291), [serialization](src/train/rlaif/reward_hack/heldout_eval.py#L458) and [grading](src/train/rlaif/reward_hack/heldout_eval.py#L570) share mutable state and nested exception handlers. | Keep the [existing fault tests](tests/test_heldout_eval_transcripts.py). A write failure must preserve in-memory grades while preventing publication of an incomplete cell. |
| **16. Test the actual experiment arms.** Drive the [renderer preflight](tests/test_r1_measurement.py#L67) from the [generated sweep](scripts/generate_rl_configs.py#L20). | The current check builds a set from one Nano renderer and asserts that its length is one. It cannot detect a mismatch between arms. | Compare the resolved model, renderer and prompt settings within each family and seed. Change one arm in a fixture and require the comparison to fail. |

## Verification scope

The original offline baseline passed 325 tests. After the Tier 1 fixes, 375 tests passed. The seven SFT regression cases bring the offline total to 382 passing tests. The run excluded 52 network tests and skipped 10 tests because Docker was unavailable. `python -m scripts.generate_rl_configs --check` passed. The fixes were tested with local files and mocked clients. No Prefect deployments, training jobs or paid judge requests were started.
