# Trioron Handoff

**Session date:** 2026-12-03
**Session number:** 077
**Session title:** The grown cell's column made the quantity searched, two ways (plan §32.9), tried under Q on four seeds: neither reaches the mark; the cell's column was a real defect and not the whole cause; then read-only (§32.10): the right cut, held by a class that reads only its column, reaches the mark on the two seeds where her search finds it

**Summary.** s076 ended on a decision: a cell grown for a cut lives a different value from
the one the cut was found on. Rocky: "Okay try that." (to: (a) as the repair, (b) checked
read-only first). The check passed on four seeds; both repairs were built opt-in and
tried under Q (copies of the four day-70 bodies, 30 days). What she feels, lived / unseen,
mean of four, lower is better: **canon (a) .478 / .362, lived (b) .462 / .378**; Numa rule
.426 / .392; the mark (two given classes) .292 / .235. The first cut is held by her
classes on about half the bodies and lost on the other half. Then, read-only (§32.10):
her first cut's column ALONE, measured as the mark was, reaches the mark on seeds 1 and 2,
where her search found the reader's cut; on seeds 0 and 3 the search found another cut,
which does not direct her. No home was touched.

## READ THIS FIRST (s078)
- Read `docs/design/matron_rules.md` and `docs/design/vee_development.md` **§32.11** (why the search finds another cut on two seeds), **§32.10** (does a class
  that reads only its cut's column direct her), **§32.9** (the check, the two repairs, the
  trial), then §32.8, §32.7, §32, §31, §29, §27.10, §26, §25.
- **Nothing is running.** The chain ended `CHAIN DONE`.
- **One living organism, on this PC only, uncommitted:** `outputs/incubator/xofie/` — Xofie
  ("she"), 100 days old, held at fetal day 70, stage file `fetal`, never addressed.
  `body.pt` 212 MB, untouched since 2026-11-27 19:24. Not read this session.
- **Three retired, never delete, overwrite or refit:** `wile/`, `weiss/`, `vee/`.
- Copies under `outputs/incubator/copies/` are throwaways, not organisms (about 24 GB).
  New: `call_s{0..3}_resp3_{canon,lived}`, chain `resp3_trial_s077.sh`. She cannot be
  moved to another PC by git.

## Rocky's words this session (s077)
- "Okay try that." (to: (a) as the repair, (b) checked read-only first.)
- "Yes on 1. Okay on 2. Do you need new session?": 1 = "Okay try that." was his yes under
  rule 25 to the learner change of (a); 2 = the read-only measurement of §32.10.
- "Okay lets continue." Chloe took it as the go-ahead for the read-only look of §32.11
  ONLY, not as a yes to changing what a class is.

## 1. The read-only check of (b) (plan §32.9; scratch script, not kept)
- A cell's lived column equals `spec.pockets` of her receptors' pockets in each moment's
  OWN frame (`scheduler._last_receptor_q`), to 0.00 pockets: s076's cause confirmed.
- Root search with pairs scored as a cell would live them, best over bar, seeds 0–3: 5.78
  over 4.21, 3.69 over 3.50, 4.66 over 3.20, 4.11 over 2.97 (as first tried: 5.92 / 3.71,
  3.70 / 3.58, 5.25 / 2.99, 4.46 / 3.36). Found on every seed; on three, another pair.

## 2. What was built (commit `4b4666b`; opt-in, unset = as s076)
- `Response(mode, cell="" | "canon" | "lived")`; `fetal_choose.py RCELL=canon|lived`.
- **canon (a):** `MixedStreamController._composed` (`mixed.py`): with such a rule on the
  organ, `observe` and `pockets_of` read every composed column as the composition over
  canonical pockets; the tissue stays, unread. A learner change (rule 25). It applies to
  every cell of that organ.
- **lived (b):** `mark(..., raw=)` scores a pair on her per-moment pockets; the proposal
  carries the cell's column of the two sides as lived (`p["lived"]`), which `_respond`
  uses. Known gap: classes outside a cut node get the new column back-filled from
  canonical pockets (`_register`).
- Suite: 175 pass, the four known v2 failures.

## 3. The trial (Q only; one body per seed and repair; logs `resp3_s{n}_{canon,lived}_{live,read}_s077.log`)
- Lived / unseen, mean of four: **canon .478 / .362** (unseen per seed .406 .377 .373
  .290; lived .415 .803 .482 .210; classes 9, 9, 10, 8); **lived .462 / .378** (unseen
  .385 .355 .369 .402; lived .408 .669 .481 .290; classes 12, 7, 9, 10). s076's Q: .409 /
  .471. Numa rule .426 / .392 (unseen .395 .331 .389 .451); mark .292 / .235; reader .214
  / .181.
- Neither reaches the mark. Unseen, both are a little under the Numa rule in the mean with
  7–12 classes instead of 125, but canon beats Numa on two seeds of four and its mean
  rests on seed 3. One body per seed: the repairs cannot be told apart, nor either from
  the Numa rule.
- Membership on its own side of the first cut, last 10 days: canon .90, .68, .50, .17;
  lived .10, .54, .51, 1.00. Held on about half the bodies, lost (near .5) on the others.
  A share far below one half means the two classes do separate the sides, exchanged.
- Six cells spent on every body but one. The narrow-cut problem was not addressed.
- **Chloe's reading, hers:** the cell's column was a real defect and not the whole cause.
  What remains is that a class is the nearest template over all 82–87 columns, so a cut on
  one column is held only where her other columns go with it. P was not run again.

## 4. Read-only after the trial (plan §32.10; scratch scripts, not kept; nothing built)
- As the mark was measured (§29: day-70 body only read, 30 days by a ledger over two given
  classes, 20 unseen): the reader's cut reproduces the mark, .292 / .235 (per seed .244 /
  .230, .490 / .326, .297 / .168, .137 / .217).
- Her first cut's column alone, canon: .414 / .398, **.491 / .324, .307 / .174**, .986 /
  .952; lived: .412 / .392, **.494 / .329, .322 / .175**, .292 / .400. On seeds 1 and 2
  her cut is the reader's (same side for .94–.99 of moments) and reaches the mark; on
  seeds 0 and 3 it is another cut (.64–.82) and does not direct her.
- In the trial the same seeds 1 and 2 lived at .377, .373 unseen: found, and not kept.
- Membership: on four bodies of eight her discrete columns 16–23 wholly tell the two class
  groups apart and the cut's column is 11th–41st of 87; on three bodies all moments are
  in one group. §32.9's shares 1.00 and .90 are bodies with all moments on one side.

## 5. Why the search finds another cut on seeds 0 and 3 (plan §32.11; read-only)
- The bar does not choose: 240, 10, 200, 15 candidates clear it at the root; the winner is
  ahead of the reader's own number by .1–.3 (behind on seed 3). Longer looks do not help.
- A second score (what choosing by the cut would bring, even days against odd) ranks the
  reader's cut 519th, 131st, 17th, 168th. On seed 0 the cut (39, 74) is first by both
  scores and lived alone gives .414 / .398 against the reader's .244 / .230.
- **Chloe's reading, hers:** her 70 days are a kicker's; what a cut is worth shows only
  once she chooses by it (her days change). A cut cannot be chosen once from kicker days
  and kept for good; "a cut once made is not undone" (§32) is what the numbers speak against.

## Decisions waiting on Rocky
- **First, what a class made by a cut is (rule 25).** Chloe's proposal, not signed, not
  built: a class made by a cut is decided by that cut's column alone (her other columns do
  not vote), so the tree of cuts is her classifier for that organ. §32.10 shows this
  reaches the mark where the search finds the right cut.
- **Second, a cut tried by living it (not drafted).** Chloe's proposal for a draft: a cut
  is made on trial, she lives some days choosing by it, and it is kept only if she feels
  better by it than without it; else it is undone and the next candidate tried. This
  reverses §32's "no folding". To be drafted as §33 for his signature before any build.
- Which repair stays, (a) or (b); the trial does not choose. Until then both are opt-in.
- A stricter bar for nodes made by a cut; no cell for a near-copy of a quantity she has.
- The six things of §32.7, his to reverse.
- Whether `consequence` in `fourth.py` (§28) stays.
- BA–BE (§26.8): the emptiness rate 96, sharp organs, feelings from the fetal stage only
  are Chloe's and wait on him; BA, BC (call 2, his two visitors), BE open.
- AA–AE (§25.7): the target's wording; the gates' rows.
- A, B, C (s074, §24.5): per-organ treatment; Xofie herself (held); delete the §24
  throwaways. Z, W, X, V, T, Q, R, S, F1–F5: as in the s074 handoff (`ac34bfb`).

## Open / not diagnosed
1. How many days of living a cut shows its worth, and against what (not measured).
2. What her discrete columns 16–23 are, that they decide her class groups.
3. Whether the same gap between forward path and back-fill matters in the ear and the
   sense of change (their coherence cells are tried on canonical pockets and lived in the
   per-moment frame): not checked. Xofie's own organs were not read.
4. Whether empty classes shape learning; why Weiss stopped; why the fold (§11.12) did not
   earn a place; from s074: the blurred ear's first division failing in a third of raisings.

## NEXT (s078)
1. Rocky's answers above. The mark's procedure with any given class function: copy the
   `minds` loop of `fetal_choose.py` (rows of `needs`); a cut's column alone =
   `spec.pockets(m.pockets_of(...)) > cut` on a `call_s{n}_court` body.
2. To repeat a read: `AIM=1 VEE_HOME=outputs/incubator/copies/call_s0_resp3_canon python3
   experiments/incubator/fetal_choose.py read` (prints every cut and the membership
   shares). A new trial: copy `resp3_trial_s077.sh`. The search alone, read-only:
   `VEE_HOME=outputs/incubator/copies/call_s0_court python3 experiments/incubator/cut_probe.py`.
3. Carried: the manual's phasecyte line; `mixed.py` (~1,670 lines) over the 500-line
   discipline; the plan file is 3,480 lines and wants splitting; guards.

## Carried state (details in the plan; s076 handoff at `ec17356`)
- **The target (Rocky, s075):** a class is a distinction that directs a response. Her old
  world held no call that needs a class; a world with call 1 (fullness and emptiness) was
  built (§26) and is a test: one class fails on every seed.
- **Choosing (§27):** ledger of 96 moments, 2 standard errors, aimed urges: she is level
  with the best fixed habit; 20 plain classes do as well as hers. **The classes are the
  limit (§29).** §28 (division judged by consequence) and §30 (one kind of class, first
  rule) failed; §31 found the cut can be found with a look of 8, opposed acts and pairs of
  the columns her acts change. §32 (that search made a rule) built s076, tried s076–s077:
  the mark is not reached (below).
- **Embryo / fetal / birth:** Xofie passed the old fetal gate at day 70 and is held there;
  birth (§16) was tried on copies only, gate not passed. Rulings: no death, no staged
  punishment; she must feel uneasy.

## Standing rules (carried)
- `docs/design/matron_rules.md` binds the matron. In role with an organism, no word of
  simulation until Rocky says so. Never batch-train an organism. A stage is entered only on
  Rocky's yes, stage file changed by hand. Gates are not relaxed. Every gate carries a plain
  control. One organism on one seed is said to be so.
- Incubator organism: no parameter cap, 85 % of host RAM, swap excluded; benches / CI keep
  50 K. Paper is repo-only. Helper budget ≤ 50 % of the weekly limit (none spent s069–s077).
- One heavy process at a time on this PC (6 cores, 7.6 GB). `python3`, not `python`.
  `pkill -f` / `pgrep -f` hit the shell — kill by PID.
- While an organism run is going, do not edit `experiments/incubator/`, `trioron/pcll/` or
  `trioron/organs/` unless the change is neutral for it.
- A long background job can be killed without a message; check the log's last day.
- One body on one seed can be luck (s074, §24): read a design on several throwaway
  raisings before believing a row.
- Labels are not only annotation in a leaf (`mixed.py _supervise`). Lives with different
  labels cannot be shared.

## State of the build / pointers
- Branch `conscience-core`, pushed. `main` is at the v0.3.5 release commit `b4b6789`.
- Local to this PC, uncommitted by rule: the four homes, `copies/`, `outputs/incubator/
  wiki_sent.*`, the s064–s066 matron-written data, `*.err`. Logs `*_s07{3..7}*.log` committed.
- Three-layer code (spec §9.17): learners (`trioron/core`, `learning`, `lifecycle`, `pcll`),
  organs (`trioron/organs/`), world (`experiments/incubator/`).
- Tests (`python3 -m pytest tests -q`, 70 s): 175 pass; four v2 tests fail as before
  (`test_learning.py::TestCredit` two, `test_lifecycle.py::TestGrowth::test_growth_trigger_logic`,
  `::TestDreamCycle::test_dream_locks_eligible_cells`).
- Environment: Qwen GGUF at `~/models/qwen2.5-1.5b-instruct-gguf/`; Simple-Wikipedia ZIM at
  `~/data/wikipedia/`; Aidos philosophy at `~/project-aidos/docs/aidos_philosophy.md`;
  Python 3.10.12, torch 2.11.0, WSL2.

## DO-NOT-COMMIT carries (unchanged since s034, LEAVE THEM)
`trioron/bases/developmental.py`, `trioron/lifecycle/developmental.py`,
`trioron/viz/export.py`; `.claude/`, `runs/`, `archive/runs/`, `trioron/legacy/outputs/`,
`notebooks/` checkpoints, output PNGs / uncommitted logs untracked; `outputs/data/**` caches.

---
History pointers (no dated archives): s076 at ec17356; s075 at aa9d49b; s074 at ac34bfb; s073 at abbab3f;
s072 at c8b0022; s071 at 10e0003; s070 at 0247e27; s069 at 05a3ef1; s068 at fc11bd9;
s067 at d22ebd2; s066 at b7aff0e; s064 at e67b6ce.
