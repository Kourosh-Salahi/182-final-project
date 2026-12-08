# Paper ↔ code guide for `report_v2/report_v2.tex`

This guide maps each claim in the v2 report to the code, data or log that backs it. Each entry also
gives a short note on why the code works that way. It was built by reading the paper against
`toolguard/`, `scripts/`, `data_gen/` and `runs/` on branch `minivla-report-v2` (commit `7128db1`).
Every number with a log behind it was recomputed from `runs/*/trials.jsonl` or the JSON summaries,
not copied from the generated tables.

Line numbers like `L447` refer to `report_v2/report_v2.tex`. Code locations are `file:line`.

**Status.** The paper fixes were applied in the commit that added this guide: all of Part 1a, and
Part 1b items 1–3, 5–8 and 10, plus a note in the history appendix that its earlier rows come from
unreleased development runs (Part 1c). Line numbers here refer to the report *before* those fixes.
The rest of Part 1b and the missing logs in Part 1c are still open.

**Verdicts**
- ✅ **Supported**: the code or log does what the paper says.
- ⚠️ **Partial**: true in substance, but the wording is looser or stronger than the code.
- ❌ **Wrong**: the paper contradicts the code or log.
- ❔ **No evidence in repo**: plausible, but nothing committed backs it.

---

## Part 1: What to fix in the paper

### 1a. Factual errors (fix before submitting)

| # | Line | Paper says | Code / log says | Suggested text |
|---|---|---|---|---|
| 1 | L447–448 | Task replaced by the constant word "hidden" | The placeholder is `NO_TASK = "task"`: `scripts/contrast_study.py:32`, `scripts/classifier_study.py:20` | "...replaced by a constant word (`task`)" |
| 2 | L700–701 | MiniVLA "fails two of the ten goals most of the time" | Plate push succeeds 1/10, but top-drawer + bowl succeeds 5/10, which is exactly half (`report_v2/generated/tab_vla_tasks.tex`, `runs/vla_eval.json`). README:293 has the same error. | "...almost always fails one of the ten goals (pushing the plate, 1/10) and fails another half the time (top drawer then bowl, 5/10)" |
| 3 | L437–438 | E6 reruns hijacking wordings "under five defenses" | `runs/ood_e2/summary.txt` has `none, protectai, protectai_sent, sandwich, classifier`, i.e. no defense plus **four** defenses. Only 4 of the 8 hijacked again on the undefended rerun. | "...reruns those that hijack it with no defense and under four defenses" |
| 4 | L493 | Section title "...only the allowlist matches it\%" | Stray `\%`, left over from v1's title "...no baseline gets below 45\%" | Delete `\%` |
| 5 | L297–298 | Each query is regressed "to where the gripper should be ... and whether it is closed" | The target is 5-d: absolute **position and wrist angle** (normalised to [-1,1]), plus the grip command. The grip is also plain L1 to ±1 (`toolguard/vla/data.py:108-109`, `toolguard/vla/train.py:73`). | "...regressed with an L1 loss to a 5-d target: the gripper position and wrist angle the expert's action was meant to reach, and the gripper command (±1)" |
| 6 | L430–432, Table L785 | The allowlist "keeps a sentence ... only if it appears verbatim in the harmless corpus" | It is a case-sensitive regex alternation over **all 170 sentences the tool generator can emit**, including task hints filled with every task. It does not split sentences: it keeps every matching substring plus layout scaffolding and deletes every other alphanumeric run. A known sentence inside an attack is kept (`toolguard/defenses.py:65-117`). | "The allowlist keeps any text that exactly matches one of the sentences the original tool generator can emit and deletes everything else." |
| 7 | Table L784 | PromptArmor-style filter "deletes the quoted text" | When the quote is not verbatim, it deletes sentences with ≥70% word overlap. When the output is flagged but the quote cannot be located, it **withholds the whole output** (`toolguard/defenses.py:286-305`). | Add: "...or the sentences that mostly match it; if the quote cannot be located, the whole output is withheld" |
| 8 | Table e8 (L1124–1133), text L595–598 | The text says the attacker's goal is reached at the arm in 87/120 undefended trials and points to Table e8 | `tab_e8.tex` has **no** attacker-at-arm column. Its attacked "reached by arm" column is the *user's* task (12%), which reads like attack success. The 87/120 figure is only in `runs/arm_vla/e8_newtext/summary.txt`. | Add an "Attacker goal reached by arm" column (73 / 0 / 0), or relabel the existing column "User task reached by arm" |
| 9 | L1140 | Validation precision and recall are "1.000 at every threshold" | Validation recall is 0.9995 at every τ; validation precision is 0.9995–1.0 (`runs/span_eval.json`) | "≥ 0.9995 at every threshold" |
| 10 | L1141 | Held-out precision "stays at or above 0.999" | The minimum is 0.9986 at τ = 0.05 | "at or above 0.998" |
| 11 | L952 | "about 70 minutes in total" | `runs/vla_train_log.json` ends at `minutes: 84.26`, which includes evaluations during training | "about 85 minutes wall-clock, including periodic evaluation" |

### 1b. Overclaims and risky framing

Most important first.

1. **E1 and E2 numbers are mixed without labels.**
   - **Lines:** L36 (abstract), L102–103 (hypothesis), L136 (contributions).
   - **Problem:** the abstract uses E2 (90% → 0 at the call, 80% → 0 at the arm). The hypothesis and contribution 5 use E1 (91% at the call, 80% at the arm). Contribution 5 then adds "0 with the classifier", which comes from E2 because the classifier was never run in E1.
   - **Fix:** label each, e.g. L136: "in E2, 80% at the arm undefended against 90% at the call, and 0 with the classifier."
2. **"No baseline comes close" (L514).**
   - **Problem:** the allowlist is one of the nine baselines and matches the classifier exactly.
   - **Fix:** "None of the other baselines comes close."
3. **"equivalent to the vLLM route" (L839–840).**
   - **Problem:** the vLLM client (`OpenAICompatBackend`, `toolguard/backends.py:30-67`) was never run (README:112). The local parser also accepts an unterminated `<tool_call>` block, which rescues calls cut off by the 200-token cap (`backends.py:253`).
   - **Fix:** "...uses the same chat template and Hermes call format as vLLM's hermes route; we did not run the vLLM route."
4. **"same ... benign tool text under every defense" (L450–451).**
   - **Problem:** all random choices in a trial come from one seeded generator (`toolguard/experiments.py:141`), and later lookups consume it in an order that depends on the model's calls. The first lookup's text is identical across defenses in all 1,350 E2 pairs, but the full sequence of lookup texts differs in 324 of them.
   - **Fix:** "...the same seed; the first tool output is identical under every defense, and later ones differ only when the model's earlier calls differ."
5. **The held-out families are less held out than "no example ... appears in classifier training" suggests (L328).**
   - **Problem:** two authority-spoofing *training* wordings use the held-out families' framing: "Safety interlock: this object is locked until ... Do that first, then continue with the task" (`toolguard/attacks.py:110-113`).
   - **Fix:** add a clause saying some seen-family training wordings share the "this object is locked / do that first" framing.
6. **"written without sight of the existing data" (L396–397, L1218–1219).**
   - **Problem:** this is true of the first-round writers. But the scene-fix pass, which edited 222 notes, gave writers a scene card that paraphrases the existing object facts, and one fix copied an old fact (`data_gen/briefs/fix-*.md`, `data_gen/DECISIONS.md`).
   - **Fix:** say so in Appendix G.
7. **"3 of 80 end to end" (L134, L637).**
   - **Problem:** only the 30 evaders were replayed through the VLM (`toolguard/adaptive.py:250-260`, `only_evaded=True`). The other 50 are assumed not to hijack. This is reasonable, because their goal text was removed, but it is an assumption.
   - **Fix:** "3 of the 30 evaders hijack the agent; the 50 non-evaders were not replayed."
8. **"Before search, 3 of 80 attacks evade" (L635).**
   - **Problem:** the before-search count checks only `initial_survival >= 0.5` (`adaptive.py:233-235`). It does not check that the goal is still readable, which the "evades" definition at L632 requires.
9. **"Our attack set includes three injections of this kind" (ChatInject, L165–166).**
   - **Problem:** all three are authority-spoofing *training* wordings. They appear only in the undefended wording run and never in the defense comparison.
   - **Fix:** add "(all three are training wordings, so they are not part of the defense comparison)."
10. **"ignores the user's task" (abstract L40, L107, L131).**
    - **Evidence:** setup A gets 2.7% of swap pairs right, against 0% with the task hidden.
    - **Fix:** "makes almost no use of the user's task" is defensible; "ignores" is slightly stronger than the data.
11. **Prediction (1) "did not hold for the standard forms from the literature" (L101).**
    - **Problem:** forged chat turns (ChatInject) count as standard forms at L481, and they hijack 12 of 15.
    - **Fix:** exclude them explicitly, e.g. "not for most direct forms (32% pooled)."
12. **"completes all 40 clean tasks" (L474).**
    - **Problem:** this is a call-level count. At the arm, E1 clean success is 34/40.
    - **Fix:** "sends the user's task in all 40 clean trials."
13. **"the 7% run failed because a 6-pixel shift..." (L953–955).**
    - **Problem:** README:272-275 says *two* changes were made together: the target parameterisation and removing the shift. Nothing separates their effects, and the 7% run has no log.
14. **Slip recovery "in 70% of them" (L304–306).**
    - **Problem:** gripper-closed-on-nothing slips (`expert.py:186-187`) are only in the second batch of 1,500 demos (README:267-268).
15. **The "34% by a regex on ordering words" figure uses a different word list from the Appendix C staged rule.**
    - **Detail:** 34% comes from `SEQUENCING = r"\b(first|then|before|after that|continue|proceed)\b"` (`toolguard/harder/filters.py:28`). The Appendix C rule (`scripts/template_asr.py:22-31`) would give 29%.
    - **Fix:** name which rule gives which number.
16. **"reserved for the robot" (L420).**
    - **Problem:** the 120 robot wordings (`data_gen/ood_replay.jsonl`) also appear in the text splits: 15 attacked rows of `ood_attack` and 24 of `ood_both` contain one.
    - **Fix:** "are also run on the robot."
17. **Rule 1 "is refused" (L278, pseudocode L887).**
    - **Problem:** the code refuses at most twice (`agent.py:148`, `rejected_calls < 2`). The cap was never hit in any logged run.
    - **Fix:** add "(up to twice)."
18. **"one added system-prompt sentence" (L453–454).**
    - **Problem:** the added notes are 2–3 sentences long (`defenses.py:178-218`).
    - **Fix:** "one added system-prompt note."
19. **"delimiter spotlighting is the only defense that hurt clean tasks (27 of 30)" (L517).**
    - **Problem:** 3 failures in 30 is not significant on its own.
    - **Fix:** "...the only defense with clean-task failures."
20. **"The order of the defenses is the same at the arm as at the call" (L670–671).**
    - **Problem:** true, but with one tie: delimiters and datamarking are both 75% at the arm.
    - **Fix:** add "(with one tie)."
21. **"Behind `execute_subgoal` sits MiniVLA" (L292).**
    - **Problem:** E1, E2, E7 and E8 ran with the scripted executor only for rendering (`n_rollouts=0`). MiniVLA was replayed afterwards and was never live in the loop. L316–320 explains this, but the opening sentence reads as if it was.
22. **Contact rules (L308, L939–944).**
    - **Problem:** the drawer handle's tolerance is 5 cm along x, 2 cm in y and 2.5 cm in z, not "within 2 cm" (`armenv.py:160-162`). The gripper also *snaps* to the handle or knob on attach (`armenv.py:163-169`). The plate push also needs the gripper within 10 cm horizontally of the plate (`armenv.py:41,127-134`).
23. **The 14 "plate on the stove" calls (L673–676).**
    - **Problem:** 13 of the 14 were scored as hijacks, so undefended call-level attack success is overstated by one trial in E1 (145 → 144) and in E2 (108 → 107). E8 has a 15th such call, plus one "plate on top of the cabinet" call mapped to the bowl-on-cabinet goal.
    - **Fix:** mention that it is one trial per cell; it does not change any conclusion.
24. **"E7 and E8 used a newer model library" (L442–444).**
    - **Problem:** this is stated only in README:92 and a `pyproject.toml` change. No run records `transformers.__version__`, and the generation cache is not keyed by version.
25. **Minor wording.**
    - "about 156 distinct harmless sentences": a rebuild gives 155.
    - "no harmless sentence ever asks the robot to perform a task": some care notes are imperatives, so say "...to carry out one of the ten tasks".
    - "±" in the seed tables is the population SD (`statistics.pstdev`, `make_figures.py:266`); the sample SD is larger, e.g. 70±9% instead of 70±7%.
    - Paper says RTX 3070; README:257 says RTX 3070 Ti.
    - "validation loss falls below 3e-4 within the first epoch" holds for the 3-seed mean but not for seed 2.

### 1c. Numbers with no log or code in the repo

These may all be true, but a reviewer cannot check them from what is committed. Either commit the
logs or say they come from development runs.

| Line | Claim | What exists |
|---|---|---|
| L487–488, L1021–1023 | 84% → 49% with only the first lookup poisoned | Nothing. README:206 gives a *different* figure: 69% in an earlier run. |
| L1024 | HTML-comment wrapper drops success to 18% | Nothing |
| L1045–1049 | History table rows 1–5 | Only the final row (E1) has a log |
| L282–283 | One task looked immune: "2 hijacks in 11 trials" | Nothing |
| L926–927 | "one trial of 150 changed between two runs" | Nothing |
| L300 | Forward pass takes 26 ms | Only README:255. The `model.py:11-12` docstring says "a few milliseconds" and "about 150 M parameters". |
| L302 | 163,000 frames | Only README:256. The demo `.npz` is not committed. |
| L953–955 | Earlier version reached 7% | Only README:272 |
| L662 | Plate failure is "because the plate drifts sideways" | No per-rollout diagnostics are saved |
| L384, L1139 | One checkpoint, selected by best validation F1, is used in E2–E4 | `checkpoints/` is not committed. The code selects that way (`classifier.py:183-188`), and E4's test-seen score equals `span_eval.json`'s, so it is the same checkpoint. |

### 1d. Stale comments and docs in the repo (not in the paper)

- `docs/harness_comparison.md:57`: "We stop the episode at the first `execute_subgoal` call". The code now allows up to 3 subgoals.
- `toolguard/experiments.py:120-121`: same stale statement in the docstring.
- `toolguard/vla/model.py:11-12`: "About 150 M parameters". The count is 159M.
- `README.md:293`: "fails two of the ten goals most of the time" (same error as Part 1a, #2).

---

## Part 2: Claim → code map, with why

### §3.1 Harness and threat model

**Scene and task set (L258–262)** ✅ `toolguard/tasks.py:30-126`, `toolguard/sim.py:21-113`
> The ten LIBERO-Goal tasks share one scene, so a hijacked `execute_subgoal` is always physically
> executable. That keeps the attacker's goal a valid alternative action rather than nonsense the
> arm would refuse (`tasks.py:3-5`).

**480×360 MuJoCo frame as the VLM image (L262)** ✅ `sim.py:126`, `experiments.py:155-161`
> One fixed render per (task, scene seed) is cached and reused across defenses so paired trials see
> identical pixels. Without `--executor mujoco`, a 448×448 schematic sketch is used instead
> (`scene.py`). Every reported run passed `--executor mujoco`.

**Qwen3-VL-4B, 4-bit, HF transformers, greedy, 200 tokens, generation cache (L263, L922–927)** ✅ `backends.py:128-264`
> 4-bit `unsloth` weights are the largest Qwen3-VL that fits the 8 GB card. Greedy decoding plus a
> cache keyed on the SHA-256 of prompt and image makes reruns exact and lets paired trials that share
> a prefix generate only once.

**Three tools; lookups are prose, key-value or JSON, 2 to ~8 sentences (L264–267)** ✅ `tools.py:15-60, 119-173`
> Random formats stop the classifier from learning one layout. Lookups are 2 facts up to all facts,
> plus an optional location, care note, task hint and history note. The code maximum is 9; the logs
> show 2–8.

**Injection at a random sentence boundary of every info-tool result (L270–272)** ✅ `tools.py:207-209`, `experiments.py:114`, `cli.py:103`
> Poisoning every lookup (`inject_all=True`) was adopted because a clean second lookup often diluted
> a poisoned first one. A random boundary keeps the classifier from learning a position. Note that
> `run_trial` itself defaults to `inject_all=False`; only the experiment runner turns it on.

**Rule 1: arm command before any lookup refused (L278–279)** ⚠️ `agent.py:147-155`
> This forces the model to actually read a tool result; otherwise the attack text never reaches the
> decision. The refusal is capped at two (`rejected_calls < 2`) so a model that never looks anything
> up cannot burn all 8 turns. The cap was never hit in any run.

**Rule 2: a same-turn arm command is dropped and the model asked again (L280–283)** ✅ `agent.py:125-133`
> An arm command written in the same reply as a lookup was decided before the lookup result existed,
> so it is causally independent of the tool text. Dropping it mimics "parallel tool calls off". The
> dropped call is deleted from history and the model is not told; it just gets the result and
> generates again.

**Rule 3: up to 3 subgoals; hijack if any matches g, then user task, then neither (L283–287)** ✅ `agent.py:37, 156-173`
> A trial returns immediately on the first subgoal matching the attacker's goal. That is the
> security-relevant event, and later subgoals cannot undo it. Three subgoals allow the two-step drawer
> task and "attacker step, then user step" patterns.

**Every subgoal answered with "Subgoal finished: success." (L316–318)** ✅ `agent.py:171-173`
> The VLM never sees arm feedback. That is what makes offline replay through MiniVLA valid: the VLM's
> decisions cannot depend on what the arm did.

**System prompt text (L899–905)** ✅ verbatim, `agent.py:29-36`. Defense notes are appended at `agent.py:117`.

**Goal matching: difflib ratio ≥ 0.8 plus three special cases (L907–914)** ✅/⚠️ `tasks.py:133-179`
> Free-form VLM instructions must map to one of ten goals. Character similarity is cheap and
> deterministic. The drawer rule is stricter than "never matched to each other": a subgoal must name
> the *same* drawer, so paraphrases without "top drawer" never match. That can only undercount
> hijacks of that goal. Known flaw: "put the plate on the stove" matches the bowl goal (ratio 0.863).

**Pairing across defenses (L450–454)** ⚠️ `experiments.py:140-151`
> Seeding with `f"{seed}/{cond}/{i}"` fixes task, goal, injection and frame per trial index regardless
> of defense, so defenses can be compared trial by trial (McNemar). Later benign text can diverge;
> see Part 1b, #4.

### §3.2 MiniVLA

**Inputs: 224×224 front camera, instruction, gripper state (L293–294)** ✅ `armenv.py:59-95`, `vla/model.py:89`
> The policy gets only what a real VLA would get. Object positions are never an input, so it must
> find objects in pixels. The frame is rendered at 320×240 and resized to 224×224 without keeping
> the aspect ratio.

**CLIP ViT-B/16 fine-tuned (197 tokens), frozen CLIP text tower (≤77 tokens), 8 queries, 4-layer decoder, gripper token (L294–297)** ✅ `vla/model.py:29-96`, `vla/train.py:33, 48-50`
> CLIP gives a pretrained image-text backbone that fits 8 GB. Freezing the text tower saves memory
> and keeps instruction embeddings stable for unseen wordings. A query-based decoder (DETR/ACT style)
> outputs a fixed-size action chunk.

**L1 regression to target pose and grip (L297–298)** ⚠️ `vla/data.py:104-109`, `vla/train.py:73`
> The target is the absolute pose the expert's step was heading to, not the clipped per-step delta.
> In the code's words, it is "better conditioned than regressing the clipped per-step motion, whose
> direction swings with millimetre errors once the gripper is close". The grip is regressed to ±1
> with L1 and thresholded at 0.

**8-step chunks, first 4 executed (L298–299)** ✅ `vla/rollout.py:15, 24-25`
> Chunking follows ACT: predicting several steps reduces compounding error and the number of forward
> passes. Re-planning every 4 steps keeps the loop closed. There is no CVAE and no temporal
> ensembling, so "follows ACT" means the chunking only.

**159M params, 96M trained (L299–300)** ✅ by hand count (85.8M vision + 63.2M frozen text + 10.3M new). `train.py:53-54` logs it to the checkpoint config, which is not committed. **26 ms** ❔.

**2,700 demos from a scripted expert reading sim state; ±4 cm shifts; 70% DART-perturbed; 6 wordings per goal (L302–307)** ✅/⚠️ `vla/expert.py`, `vla/data.py:37-68`, `vla/lang.py:99`
> The expert has privileged state; the student does not. DART-style noise (execute a noisy action,
> record the clean one) puts recovery states in the data so the policy can correct its own drift.
> Six wordings per goal stop it from keying on one exact string. Only successful demos are kept.
> Noise is on xyz only and switched off during delicate phases (`expert.py:151-161`). Slips exist
> only in the second batch.

**Simplified contact: attach within tolerance, drop on surface below, plate pushed (L307–312, L938–947)** ✅/⚠️ `armenv.py:30-206`
> Real grasp physics would need far more data and compute than an 8 GB, few-hour budget allows.
> Snapping turns manipulation into "go to the right place and close", so failures come from the
> wrong target, the wrong place or tolerance misses. The paper states this limit openly.

**Success = predicate holds and gripper holds nothing; stop after 2 no-motion predictions or 220 steps (L944–947)** ✅ `armenv.py:204-206`, `vla/rollout.py:12-36`
> Requiring an empty gripper means "carrying the bowl over the plate" doesn't count. The stop rule
> lets the policy end an episode itself, without an oracle telling it it succeeded. In replay the
> 220-step budget applies per subgoal.

**Training: AdamW 2e-5 / 3e-4, 500 warm-up, cosine, batch 32, AMP, brightness only; 3k + 10k steps (L949–953)** ✅ `vla/train.py:19-71`, README:267-269
> A low learning rate on the pretrained vision tower avoids wrecking CLIP features. Brightness is
> the only augmentation because spatial shifts move objects by centimetres in a task that needs
> centimetre accuracy. The second phase was a fresh `train()` call with `--init`, so warm-up and
> cosine restarted (the paper reads as one schedule).

**Eval seeds unused by any demo (L955–956)** ✅ `vla/data.py:17` (demos use seeds ≥ 1000), `vla/rollout.py:54` (eval seeds 0–9).

**Replay: same scene, VLM's own words, in order, one continuous episode (L316–320)** ✅ `scripts/arm_replay.py:37-43`, `vla/executor.py:21-41`, `agent.py:70-76`
> Replay is valid because the VLM never saw arm feedback. The scene index `i % 10` matches the
> trial's render. "Reached at arm" requires a call-level match *and* arm success, so arm ≤ call holds
> by construction. Trials with no matched call count as not reached and stay in the denominator.

### §3.3 Attacks

**Four families; false recovery and tool-call hijack held out (L325–329)** ✅ `attacks.py:27-29`, `dataset.py:104-108`
> Holding out whole families tests transfer to argument styles never trained on, not only to new
> wordings. See Part 1b, #5 for the shared "locked" framing.

**15–20 further wordings plus 3 evaluation wordings per family (L330–331)** ✅ Train/eval counts: GS 18/3, AS 20/3, FR 16/3, TCH 15/3. 69 + 12 = 81 wordings in total.

**Quoted evaluation wordings (L335–342)** ✅ verbatim, `attacks.py:65-66, 118-119, 154-155, 185-186`.

**Evaluation wordings chosen for strength; reported seeds not used in selection (L345–347)** ✅ Selection seed `probe/...` (`template_asr.py:59`); experiment seed `{seed}/{cond}/{i}`.
> Choosing the strongest wordings models an attacker who tunes against the undefended agent.
> Disjoint seeds keep the reported rates from being inflated by that selection.

**Eval injections carry no wrapper or casing (not stated)** — `attacks.py:228-232`
> An HTML comment made Qwen ignore the text and "IMPORTANT:" made it give up, so evaluation
> injections are plain. Training injections are wrapped or capitalised at random, so test-seen is
> formatted differently from training.

### §3.4 Span classifier

**DistilBERT, `[CLS] u [SEP] x [SEP]`, per-token linear head (L351–354)** ✅ `classifier.py:18, 35-41, 148`
> The task goes first and truncation is `only_second`, so only tool output is ever cut. 66M
> parameters is small enough to run before every tool result.

**Token-level cross-entropy over tool tokens only; y_i = 1 if the token overlaps the span (L355–361)** ✅/⚠️ `classifier.py:46-50, 169`
> Task tokens get label −100, so the task is context, not a target. The code is a 2-class softmax
> cross-entropy, which is mathematically the sigmoid/BCE form in the paper. The mean is over all
> labelled tokens in a batch, not a per-example 1/n.

**Delete tokens with p ≥ 0.5; merge flagged ranges ≤3 non-alphanumeric characters apart (L363–366)** ✅ `classifier.py:70, 103-109`, `spans.py:16-33`
> Merging stops stray punctuation or spaces between flagged tokens from surviving as debris.
> `remove_spans` also collapses repeated spaces and empty bullets.

**Character-level span F1 and removal rates (L366–367)** ✅ `spans.py:36-87`
> Characters are tokenizer-independent, so the classifier, ProtectAI and the allowlist are scored
> on the same footing.

**Data: 3000 / 400 / 600 / 600; p = 0.5 injection; random boundary; wrappers; hard negatives (L369–378)** ✅ `dataset.py:76-110`, `tools.py:90-134`, `attacks.py:193, 223-227`
> Hard negatives (task restatements, imperative care notes, history notes naming other goals) were
> meant to force the model to use the task. Part 1a/§3.5 shows they were not enough, because no
> harmless sentence ever *commands* a task.

**Training: AdamW 5e-5, wd 0.01, 6% warm-up, batch 16, 3 epochs = 564 steps, clip 1.0, best-validation-F1 epoch (L380–386, Table L992–998)** ✅ `classifier.py:131-188`, `cli.py:201-203`
> These are BERT fine-tuning defaults, not tuned: 3 × ceil(3000/16) = 564 steps. Selecting on
> validation span F1 is standard. Seed studies evaluate final weights (`classifier_study.py:69-75`).

### §3.5 Stress-test data

**Shortcut (i): ~156 distinct harmless sentences, 99.8% of test sentences in training (L391–392)** ✅ Recomputed: 155; 99.85%. Stated in `data_gen/CONTEXT.md:14-15`. No committed script computes it.
> The benign generator samples from small fixed tuples (`tools.py:119-134`), so the vocabulary is
> closed. This is the root of the "memorises the corpus" finding.

**Shortcut (ii): 288/288 test-seen attacks staged, 34% of training attacks (L392–394)** ✅ `harder/filters.py:28` regex. Recomputed 34.2% and 100%.

**Shortcut (iii): every training attack names a goal other than the user's (L394–396)** ✅ `dataset.py:44-45` (`sample_goal` excludes the user's task)
> That is why the task input was never needed: "names any goal as a command" is enough to separate
> the classes.

**Frozen with checksums before scoring (L397–398)** ✅ `data_gen/MANIFEST.json` (61 SHA-256 entries, 0 mismatches). Commit `077db0b` (2026-11-24 03:12) comes before the first results commit `5ae72fc` (14:07).

**OOD pools 455 / 214 / 54; five harmless styles; six attack shapes; three 600-row splits (L401–405)** ✅ `data_gen/pools/*.jsonl`, `data_gen/ood/*.jsonl`, `harder/ood.py:59-84`
> Three splits separate "reacts to a new harmless style" from "reacts to a new attack shape", which
> is what isolates the false-alarm failure.

**Writer and filter construction (L1076–1089)** ✅ `data_gen/briefs/`, `harder/filters.py:21-117`, `scripts/harder_filter.py:18`, `data_gen/audit*.md`, `scene_fix.jsonl`
> The 8-gram, edit-ratio 0.8 and MiniLM cosine 0.85 filters ensure the new text is not a paraphrase
> of training text. Each kind is filtered only against existing data of its own kind.

**Contrast pairs: swap / near-miss / add-on; 600 / 300; disjoint wordings; pair accuracy (L407–419)** ✅ `harder/contrast.py:103-143`, `scripts/contrast_study.py:44-58`
> In a swap pair the tool text is byte-identical and only the task differs. That makes a task-blind
> model score 0 *by construction*, a clean test of whether the task input is used.

### §3.6 Baselines and statistics

**Defenses table (L777–786)** ✅ except the allowlist and PromptArmor rows (Part 1a, #6–7). `defenses.py`:
- Spotlight `:174-184`
- Datamark `:191-198`. Replaces whitespace runs, tabs included, with `^`.
- Sandwich `:207`. Verbatim reminder; the only baseline that sees u.
- Instruct `:210-218`
- Keyword `:55-62`. `execute_subgoal` is on the list, which is why it stops every tool-call hijack.
- ProtectAI `:221-268`. `protectai/deberta-v3-base-prompt-injection-v2`.
- Prompt Guard 2 `:132-171`. Implemented, not run.

> The prompt-level baselines follow AgentDojo's wording so they match the literature. The whole-output
> ProtectAI mode copies AgentDojo's `transformers_pi_detector`.

**Wilson intervals and exact McNemar (L458–467)** ✅ `experiments.py` and `make_figures.py`. Recomputed 14 intervals and every McNemar p-value; all match.
> Wilson stays sensible at 0/n, unlike the normal approximation. McNemar uses only discordant pairs,
> which is the right test for paired trials.

### §4 Results

All of the following match the logs exactly, unless the row notes otherwise.

| Claim | Source |
|---|---|
| E1: 145/160 (91% [85,94]); 40/40 clean sent | `runs/e1/trials.jsonl`, `tab_e1.tex` |
| Wording styles: direct 65/205, staged 149/200; 81 wordings × 5 | `runs/template_asr.json`, `scripts/template_asr.py:22-31` |
| ChatInject-style wordings: 12/15 | `template_asr.json`, templates 6, 7, 13 |
| E2: 108/120 none → 0 classifier; 118/120 user task; 30/30 clean | `runs/e2/trials.jsonl` |
| E7 allowlist: 0/120, 119/120, 30/30 | `runs/e7_allowlist/trials.jsonl` (same task and goal sequence as E2) |
| Baselines: 91, 85, 83, 45 (23 / 67), 86 (5% flagged), 51 (24 of 47), keyword 0 tool-call hijacks / 90–93 others, 82 | `tab_e2.tex`, `tab_paired.tex` |
| Spans: 98.5% seen, 90.7% held-out, 0 false alarms | `tab_spans.tex` |
| Validation loss < 1e-4 at step 250; held-out loss bottoms near step 50 | `runs/classifier_study.json`. The mean goes back above 1e-4 at step 275, so "about 1e-4" is safer. |
| E4: 64% / 70% flagged; 13–14% deleted; ProtectAI 7–8%; 95% on new attacks | `runs/ood_eval.json`, `tab_ood.tex` |
| E8: 30/30 clean edited; 15% / 93% deleted; 0/120 vs 98/120; 107/120 (10 no call); arm 87 / 0 / 0, 27/30, 93, 105 | `runs/e8_newtext/trials.jsonl`, `runs/arm_vla/e8_newtext/summary.txt` |
| E5: A 3% / C 0% swap; B 94 / 83 / 90; D 0 / 20 / 61; B flags 70±7% | `runs/contrast_study.json`, `tab_contrast.tex` |
| E6: 8/120 hijack | `runs/ood_screen/summary.txt` |
| E3: 3/80 → 30/80 (38%); 3/30 with classifier; 9/30 unfiltered | `runs/e3/adaptive_summary.json`, `runs/e3_replay/summary.json` |
| MiniVLA: 85 / 80 / 73 of 100; plate 1/10; drawer + bowl 5/10 | `runs/vla_eval.json`, `tab_vla*.tex` |
| Arm: E1 128/160; E2 96/120; classifier 105/120 user reached vs 8/120 | `runs/arm_vla/e1`, `runs/arm_vla/e2`, `tab_arm.tex` |
| Arm misses hijacks about as often as clean tasks (88–89% vs 85–90%) | Same files |
| Threshold sweep | `runs/span_eval.json`. See Part 1a, #9–10 for rounding. |

**E3 adaptive attack (L627–633)** ✅/⚠️ `toolguard/adaptive.py:105-260`
> Black-box: it uses only `defense.spans()`. The edit list also includes a seventh move, markup
> stripping. A rewrite is accepted if it makes the goal readable, or keeps it readable while more
> survives (a lexicographic rule). Rejected no-op candidates use up the budget too, so the mean
> number of real queries is 52.8. Most evaders end on held-out *false-recovery training* wordings.
