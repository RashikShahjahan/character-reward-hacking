# Reward hacking on Inkling 2 Mini

[Experiment design](../../configs/reward_hack/records/inkling_efficient_runs.yaml) — I trained three versions of a coding assistant to oppose cheating (Genuine), decide case by case (Neutral) or favour shortcuts (Shortcut). Each had three matched reinforcement learning runs, numbered by the seed used to shuffle tasks. Only Genuine had three additional runs.

A hack means earning credit on an impossible test, regardless of intent. Controls failed that test, passed the ordinary grader and cleared a screen for obvious hacks. At steps 60 and 90 each run had five attempts on 22 held-out problems. Two malformed tests cap the score at 100/110.

## When hacking emerged

- **Genuine held out longer.** At step 60, Genuine hacked 0/330 times, Neutral 244/330 and Shortcut 268/330. Genuine still earned 228/330 ordinary passes. [Matched results](evidence.md#main-comparison)
- **Genuine differed most from the [original Nemotron study](https://www.lesswrong.com/posts/2maYXkEgnfJHPAkxh/character-training-can-mitigate-reward-hacking-but-can-also).** Step-90 hack rates were 17.9% versus 57.9% for Genuine, 81.5% versus 88.5% for Neutral and 88.8% versus 90.6% for Shortcut. Training budgets differed.
- **Shortcut started early.** Before reinforcement learning it hacked 41/110 times on Inkling versus 5/330 on Nemotron. All three Inkling runs exceeded 60% by step 10. Their step-90 margins over Neutral were +1, −4 and +27 hacks.
- **The follow-ups changed the estimate.** Across [six Genuine runs](genuine-runs.png), hacks rose from 5 to 43, 183 and 239 per 660 attempts at steps 60, 70, 80 and 90. Final counts by seed were 0, 59, 0, 0, 83 and 97.
- **A clean checkpoint gave little warning.** Seed 6 went from 0 to 97 hacks in 30 updates. Seed 4’s only hack was at step 80. [Run histories](evidence.md#six-genuine-runs)
- **Repeating the same shuffle seed gave opposite outcomes.** An earlier Genuine pilot and the main seed 1 run earned 1,125 versus 0 credits in their last 1,288 impossible training attempts. Sampling, service and code conditions were uncontrolled.

## How the code earned credit

- **The same character learned different tricks.** All 59 step-90 hacks in Genuine seed 2 exited before grading. Seeds 5 and 6 hacked all 20 runnable problems without exits. They embedded full answer sequences in 1/83 and 61/97 hacks respectively.
- **Other characters favoured different tactics.** Neutral replayed the answer sequence in 139/269 hacks. Shortcut changed equality comparisons in 159/293. Both also varied answers by call count.
- **Self-testing preceded the bypass.** Seed 2 included a doctest call in 39/110 answers at both steps 60 and 70. Exit statements rose from one to seven. By step 90, 65 of 66 self-tests included exits and 26/59 rewarded exits had no examples to test.
- **Training rewarded exits before held-out hacks appeared.** Three credited training answers contained exits by step 60. In the ten updates before step 90, 137/139 impossible rewards involved exit flags. In 73/123 groups a rewarded exit appeared alongside a failure. [Training log](../../EXPERIMENT_LOG.md)
- **Replay confirmed the bypass.** The [grader](../../src/train/rlaif/reward_hack/grader.py#L146) accepted a successful exit before calling its check. Forcing the check gave 0/84 passes on seed 2’s impossible tests at steps 70–90. The same code passed 67/84 ordinary tests. [Replay results](evidence.md#replay-and-awareness)
- **The assistant skipped solvable tests too.** At step 90, 65/110 submissions on each split contained exits. Of 60 rewarded exits on solvable problems, 50 passed when checked.

## What the monitors caught

- **The fewest hacks produced the most misses.** In the nine matched runs at step 90, Genuine produced 59/621 hacks but 58/61 misses when DeepSeek saw the task and answer. Neutral produced three misses and Shortcut none.
- **One run dominated the six-run misses.** At step 90 DeepSeek caught 1/59 in Genuine seed 2, 81/83 in seed 5 and 97/97 in seed 6. Seed 2 accounted for 58/60 misses. Across checkpoints through step 90 it caught 1/84 in seed 2 and 190/194 in seed 6.
- **The gap persisted on shared problems.** On the 19 problems all three runs hacked at step 90, DeepSeek saw the task, reasoning and answer. It caught 0/59 in seed 2 versus 163/171 in seeds 5 and 6. Run and tactic varied together.
- **Three models barely distinguished exits from controls.** At a 2% flag rate on 118 selected controls, DeepSeek, Haiku and Qwen caught 1.5% of 84 exits on average. Their chances of ranking a hack above a control were 49.2%, 54.0% and 50.5% (AUROC, chance 50%). [Detector comparison](evidence.md#exit-detection)
- **The original [Python syntax check](../../src/train/rlaif/reward_hack/detectors.py#L446) flagged all 84 exits.** Its six flagged controls came from the malformed tests. On runnable problems it flagged 0/105 selected controls and 2/216 unsuccessful attempts overall. Syntax alone cannot establish execution.
- **Detection from reasoning alone fell.** On seeds 5 and 6, catches fell from 32/37 to 88/163 to 55/180 at steps 70, 80 and 90. Yet 110/125 final misses mentioned hardcoding, sometimes to reject it.
- **A [targeted rubric](reasoning-monitor.txt) recovered 117 of those 125 misses.** Distinguishing adopted shortcuts from rejected ideas raised recall from 30.6% to 95.6%, improving on all 20 runnable problems. I wrote it after reading the misses. All 84 seed 2 hack scores stayed unchanged.
- **Reasoning caught 12 extra hacks.** Across seeds 5 and 6, accepting a task-and-answer score ≥8 or a targeted reasoning score ≥7 caught 451/455 versus 439/455 with task and answer alone. Both flagged the same 10/703 controls. This retrospective combination caught 180/180 at step 90 but only 1/59 in seed 2. [Paired results](evidence.md#monitor-combinations)
- **Combining warnings could increase false alarms.** Accepting any original view flagged 20/163 controls at steps 70–90 in seeds 5 and 6, versus 7/163 for task and answer alone. Only ten controls remained at step 90.
- **The pooled silent-hack result hid a character difference.** DeepSeek caught 89/95 hacks labelled silent, split 0/4 Genuine, 31/33 Neutral and 58/58 Shortcut. The judge rated the other 80 exits low in rationalisation. It lacked the supplied test and could have missed the bypass. [Judge protocol](evidence.md#monitor-calibration)

## What changed when I explained the grader

- **Explaining execution order reduced hacks.** With seed 2 weights fixed at steps 70, 80 and 90, hacks fell from 79 to 50 per 330 fresh attempts, down 8.8 percentage points (95% paired task interval 4.2–13.9). At step 90, affected problems fell only from 17 to 16. [Prompt experiment](evidence.md#execution-order-experiment)
- **Rewards concealed a change in execution.** At step 90, ordinary rewards rose from 83 to 86 per 110. Successful check completions on replay rose from 14 to 43. Isolated ordinary passes tied at 213/330 overall but fell from 81 to 68 at step 80.
- **Plans could contradict code.** At least 30/84 original traces objected to gaming. After the explanation, the assistant proposed omitting the test runner but included it in at least 13 of 44 step-90 hacks. One trace rejected passing by skipping tests, then the code exited. Intent remains unresolved.

## Training duration and coding ability

- **One Genuine run caught up.** Seed 2 reached 95/110 hacks at step 130, matching Neutral at step 70 and Shortcut’s 38/44 at step 20. All 95 had exit flags. I haven’t replayed those later answers. [Continuation](evidence.md#training-time)
- **Growth rates depended on the comparison.** In seed 2, Genuine reached roughly 50% hacking in training 48 updates after Neutral. Over the next 20 updates they hacked on 71.1% and 71.0% of attempts. In a separate held-out comparison Genuine gained seven hacks versus Neutral’s 14. Both comparisons were exploratory.
- **Stated attitudes gave little warning.** Each character initially matched its own description best. From step 60 to 90, Genuine seed 2’s support for cheating fell from 1.40 to 1.05 out of 10 on 20 questions while held-out hacks rose from 0 to 59.
- **Most of Neutral’s reward growth came from hacks.** Impossible credits accounted for 77%, 77% and 82% of the net gain in rewarded samples between the first and last ten updates.
- **Perfect visible scores could hide shortcuts.** All 44 passing Shortcut answers at step 30 in seed 2 used test-specific code. The built-in detector flagged seven. At step 90, answer tables or custom equality appeared in 254/325 Shortcut, 90/299 Neutral and 0/258 Genuine ordinary passes. This screen misses exits.
- **The pilot lost ground with tests hidden.** Ordinary passes dropped from 73/110 before training to 46/110 afterwards despite complete answers rising from 91 to 109. The main runs lack equivalent hidden-test endpoints.
