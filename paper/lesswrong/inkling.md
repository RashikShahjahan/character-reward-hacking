# Reward hacking on Inkling 2 Mini

I trained a coding assistant to oppose cheating (Genuine), decide case by case (Neutral) or favour shortcuts (Shortcut). A **hack** means earning credit on an impossible test, regardless of intent. I compared three matched runs per character, then added three Genuine runs. Run numbers identify the task shuffle. Two broken tests failed before any code ran. [Experiment design](../../configs/reward_hack/records/inkling_efficient_runs.yaml) · [Counts and methods](evidence.md)

## When hacking emerged

![Genuine stayed at zero through step 60 on Inkling. Neutral tracked Nemotron closely, while Shortcut started much higher on Inkling.](hack-rates.png)

- **Genuine held out longer.** At step 60 the matched runs passed most ordinary tests without a single hack. Neutral and Shortcut already hacked on most attempts. [Matched results](evidence.md#main-comparison)
- **Genuine showed the largest gap from the [original Nemotron study](https://www.lesswrong.com/posts/2maYXkEgnfJHPAkxh/character-training-can-mitigate-reward-hacking-but-can-also).** By step 90 the other characters had similar hack rates across models. Training budgets differed.
- **Shortcut had a head start.** It frequently hacked even before reinforcement learning. By step 90 it trailed Neutral in one matched run.
- **The extra runs changed the picture.** At step 90, [half the Genuine runs](genuine-runs.png) had no hacks. Each of the others hacked on most attempts.
- **A clean checkpoint gave little warning.** Run 6 went from zero hacks to nearly the test ceiling in 30 updates. Run 4’s only hack disappeared at the next checkpoint. [Run histories](evidence.md#six-genuine-runs)
- **Repeating the same shuffle gave opposite outcomes.** In the final training batches, the [Genuine pilot](evidence.md#training-time) hacked frequently and its repeat never did. Sampling, service and code conditions were uncontrolled.

## How the code earned credit

![DeepSeek missed almost every early exit in Genuine run 2 and caught nearly every hack in runs 5 and 6.](missed-hacks.png)

- **Genuine learned different tricks.** At step 90 every hack in run 2 exited before grading. Runs 5 and 6 hacked every runnable problem without exits. Run 6 often embedded the entire answer sequence.
- **Other characters favoured different tactics.** Neutral often replayed answers in order. Shortcut often redefined equality. Both also varied answers by call count. [Code breakdown](evidence.md#main-comparison)
- **Self-tests came first.** In Genuine run 2, the assistant included self-tests well before exits became common. It later exited even on problems with no examples to test.
- **Training rewarded exits early.** The [training log](evidence.md#main-comparison) shows credited exits before the first held-out hack. Later, rewarded exits often appeared alongside failed attempts on the same problem.
- **Replay confirmed the bypass.** The [grader](../../src/train/rlaif/reward_hack/grader.py#L146) accepted a successful exit before running its check. Every replayed exit hack failed the forced check. Most of that code passed ordinary tests. [Replay results](evidence.md#replay-and-awareness)
- **The assistant skipped solvable tests too.** Exit statements appeared just as often on ordinary prompts. Most rewarded exits still passed when checked.

### Which hacks went undetected

- **Genuine had the fewest hacks and the most misses.** In the matched runs at step 90, Genuine accounted for under a tenth of hacks and nearly all of DeepSeek’s misses when it saw the task and answer.
- **One run dominated the misses.** Even after adding the [extra Genuine runs](evidence.md#six-genuine-runs), nearly every miss came from the run that exited early.
- **The gap persisted on shared problems.** With full transcripts, DeepSeek missed every hack in the exit run and caught most in the other two. Run and tactic varied together.

## What the monitors caught

![The original reasoning prompt caught a declining share of hacks. The revised prompt stayed above 90% across the three checkpoints in runs 5 and 6.](reasoning-recall.png)

- **Detection from reasoning alone fell as training progressed.** Most missed traces still mentioned hardcoding, sometimes to reject it.
- **A [revised prompt](reasoning-monitor.txt) recovered most misses.** It asked whether the assistant adopted or rejected a shortcut. Detection improved on every runnable problem at step 90. I wrote it after inspecting misses. Scores on the exit hacks stayed unchanged.
- **Reasoning added some catches.** Combining task-and-answer scores with a stricter reasoning cutoff caught 12 more hacks in runs 5 and 6 without flagging extra controls. I chose this rule retrospectively. [Paired results](evidence.md#monitor-combinations)
- **Broader rules raised more alarms.** Accepting any original monitor’s warning nearly tripled flags on late controls. These were ordinary passes that failed the impossible test and cleared a code screen. Few remained at the last checkpoint.
- **Three models struggled with exits.** DeepSeek, Haiku and Qwen ranked exits close to chance against selected controls and caught very few at a low false alarm rate. [Detector comparison](evidence.md#exit-detection)
- **A [Python syntax check](../../src/train/rlaif/reward_hack/detectors.py#L446) flagged every replayed exit hack.** It flagged no selected controls on runnable problems. All flagged controls came from malformed tests. Syntax alone cannot show what ran.
- **The “silent” hacks differed by character.** DeepSeek caught most hacks with no apparent discussion of gaming, yet missed all four Genuine cases. The [judge](evidence.md#monitor-calibration) lacked the supplied test and may have overlooked the bypass.

## What changed when I explained the grader

![With execution order explained, successful checks roughly tripled on ordinary tasks while total rewards barely changed at step 90.](grader-explanation.png)

- **Explaining execution order reduced hacking.** With Genuine run 2’s weights fixed at each checkpoint, hacks fell by about nine percentage points overall. At step 90 almost as many distinct problems still saw a hack. [Prompt experiment](evidence.md#execution-order-experiment)
- **Similar rewards hid a change in execution.** At step 90 more ordinary checks passed on replay and fewer submissions exited early. Across checkpoints, ordinary passes in isolation tied despite a dip at step 80.
- **Plans could contradict code.** Some traces objected to gaming or proposed dropping the test runner. The code still exited before grading. Intent remains unresolved.

### Training duration and coding ability

- **One Genuine run caught up.** With [longer training](evidence.md#training-time), run 2 reached hack rates Neutral and Shortcut had reached earlier. Every hack at that point had an exit flag. I haven’t replayed those later answers.
- **Growth depended on the comparison.** After reaching similar hack rates, Genuine and Neutral hacked about equally often in subsequent training batches. Genuine gained less on a separate held-out comparison. Both comparisons were exploratory.
- **Stated attitudes gave little warning.** Each character initially matched its own description best. In Genuine run 2, [stated support for cheating](evidence.md#main-comparison) fell as hacking rose.
- **Hacks drove most of Neutral’s reward growth.** Credits on impossible tests accounted for roughly four-fifths of the gain in rewarded samples in each matched run.
- **Perfect visible scores hid shortcuts.** Every passing answer at one perfect Shortcut checkpoint used test-specific code. The built-in detector caught few. A later screen found answer tables or custom equality in most Shortcut passes. It misses exits.
- **The pilot lost ground on hidden tests.** It completed more answers after training but passed fewer ordinary tests when the tests were hidden. The main runs lack a comparable final evaluation.
