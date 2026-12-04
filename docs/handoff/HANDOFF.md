# Trioron Handoff

**Session date:** 2026-12-04
**Session number:** 079
**Session title:** Drafting only: the image draft rewritten to Rocky's patch-scanner idea; the router frame drafted into the plan as §34 for his signature; nothing built, nothing run

**Summary.** Rocky: "Chloe, lets continue our work." Chloe did item 1 of the s078 NEXT:
(1) `docs/design/router_drafts/image_s078.md` rewritten (hers, s079) to his idea: a
phasecyte leaf scans 7x7 patches and gives each a class of her own plus the top-two
reading; a small conv net decides on the 8x8 grid. (2) The whole frame drafted as plan
§34 (`docs/design/vee_development.md`), short, pointing to the three drafts. Found while
reading: the s052 tokenizer record (tokens read 7–10 pp under the numbers they were cut
from) bears directly on his idea and is now in the draft. **Nothing was built, no code
was touched, no body was read, no test was run. Neither draft is signed.**

## READ THIS FIRST (s080)
- Read `docs/design/matron_rules.md`, then plan §34 (`docs/design/vee_development.md`, the
  last section), then `docs/design/router_drafts/image_s078.md` (rewritten s079) and the
  other two drafts, then sections 1–3 below (the s078 study, carried whole), then spec
  §10.3–§10.7.
- **Nothing is running.**
- **One living organism, on this PC only, uncommitted:** `outputs/incubator/xofie/` — Xofie
  ("she"), 100 days old, held at fetal day 70, stage file `fetal`, never addressed.
  `body.pt` 212 MB, untouched since 2026-11-27 19:24. Not read this session.
- **Three retired, never delete, overwrite or refit:** `wile/`, `weiss/`, `vee/`.
- Copies under `outputs/incubator/copies/` are throwaways, not organisms (about 24 GB).
  She cannot be moved to another PC by git.

## Rocky's words this session (s079)
- "Chloe, lets continue our work." Nothing else yet; the drafts wait on him.
- His s078 words on the router and the patch scanner are quoted in plan §34.1 and in
  section 0 of the image draft; the full record is the s078 handoff at `88d43d5`.

## What s079 did
- **Image draft, rewritten.** One leaf, 50 columns (49 pixels + a reference column), scans
  Fashion-MNIST in 7x7 patches at step 3 (64 per image), with no labels. Per patch she
  gives (top class, second class, top margin, gap, state). A conv net of about 7 K numbers
  reads the 8x8 grid. Seven arms in part A (hers class-only, hers with top-two, k-means,
  k-means with two centres, random codebook, the same net on pixels, bag of tokens);
  part B brings two withheld garment classes into her stream late and reads new classes
  born, old tokens held, and the decider with only new rows trained. Gates G1–G3 proposed.
- **Read in the code while drafting (Chloe; nothing run):** a constant column is starved
  at genesis and a column of 8 or fewer values is a discrete line, and neither sets the
  frame (`progenitor.py:236-250`, `core/scheduler.py:264-289`), so a reference column
  needs a tiny jitter to count; membership reads canonical pockets clamped to 1..999
  (`mixed.py:328, 365`), so "no ink" counts in her choice of class though it deposits
  nothing in the lock-in, and a blank patch would be a class of hers, not EMPTY.
- **Record found:** `docs/design/canonical_frame_primitives.md` §2c (s052): a k-means
  codebook of windows on CIFAR read under the un-quantised numbers in every row.
- **Plan §34** (numbered 34 because s077 gave §33 to "a cut tried by living it", not
  drafted): the frame and what he settled; the two shared pieces (the top-two reading as
  `trioron/pcll/reading.py`, the reference column) with a four-row synthetic check; the
  three trials in a table; Chloe's reading of his answer (a); where it does not fit her;
  four questions for him.

## 1. The s078 study, carried whole (Chloe's reading throughout; for Rocky to correct)

**How the phasecyte learns, as the spec and the code have it.**
- A value becomes a phase (1,000 pockets, per-sample contrast); a moment is a row of unit
  phasors. Nothing is fitted. Learning is ADDING phasors: what recurs adds in phase and
  grows as N, what does not random-walks as √N. The √N floor is the only bar, and it has
  no parameter (design §5: "the basis mean+k·std never had").
- A class is a signature: the mean phasor per column (angle = where, length = how tight).
  A moment joins the class whose signature it matches best (matched filter over all read
  columns). A column on which two signatures are equal gives exactly nothing to the choice
  between them (`resolve.py`: the gap is read on `T_top − T_2nd`).
- Three states, one per period: EMPTY (grow a sense), FRUSTRATED (grow a distinction:
  divide, or a cell), RESOLVED (grow nothing). Growth is a BET: it carries its subject and
  is settled only on what arrives after it exists (D9, D13); a failed bet is retired
  (D16), votes move, Numa / Mima take a division back.
- Labels are a reference carrier (`labels.py`, Rocky's design s034): the row deposits as
  any row, and also into its label's tap; a labelled member is evidence and routes to the
  class of its label (`_supervise`). The design of record, last item of §10 (s034): a
  buffer's blend identity is label information; "the lever is a label source
  (reward/valence)".

**What s075–s077 built instead (`fetal_choose.py`, `organs/response.py`, `_respond`).**
- The ledger is a table of mean change in feeling per (class, act): a value table.
- The response rule is a threshold search: 7 quantile cuts per column and per pair of
  columns at 10 weights, scored in standard errors, even days against odd, a bar from 20
  time-shifted repeats. That is a decision-tree split found from a batch of her days.
- Where it met her it switched her off: its cells are "not on a coherence trial"
  (`self._watch.remove(pend)`), "outside the council: no vote is moved", "a cut once made
  is not undone", and while it is on, her coherence divisions, cells and the court rest.

**The three faults read as one seam.**
1. §32.8, the grown cell's column: a threshold needs one fixed scale; her receptors are
   contrast per moment. A frame fault only a threshold can have.
2. §32.10, "her classes do not keep a cut": a class is a signature over all columns, not
   a side of a threshold. The two classes were filled with her newest 400 moments on each
   side, so their signatures differed on whatever else those moments differed in (columns
   16–23), and membership followed that.
3. §32.11, "a cut cannot be chosen once from kicker days": in her own law no growth is
   chosen once; it is a bet settled on later deposits. The rule had removed the settling.
- Not a seam, and no formulation escapes it: 70 days of random kicks hold little evidence
  for the reader's cut (§30.7: 2.0–2.9 standard errors).

**What the native form would be (NOT drafted, NOT signed, nothing built; rule 25).**
- Her feeling after an act is her label. A moment is tagged, a little later, with the act
  that followed it and whether she then felt better or worse than after staying still.
- A class whose tagged members disagree for the SAME act is frustrated in the spec's own
  sense. The test is the resolver's: the two tag signatures inside the class, their gap
  against its √N band. One test per class and act, no cut search, no shuffled bar.
- If resolved, the class divides into the two tag signatures. Membership then holds the
  division by construction, since the signatures are what it was made from; columns that
  do not differ between them do not vote. CORRECTED the same session (section 2): two
  signatures hold a two-column quantity only in part (.92); a cell on the pair is still
  needed for the rest.
- The division is a bet: settled on later moments (does she feel better choosing by it),
  taken back if not. That is the "cut tried by living it" of the s077 handoff, already
  her law.
- Not known: whether a pair of signatures holds the reader's distinction on her data
  (memory less what she holds, about 2.5 to 1); whether tags at 8 moments carry enough;
  how the circle's wrap (pockets 1 and 999 are neighbours) treats a low / high split.

## 2. Checked by running, after Rocky asked (s078; scratch scripts, not kept; synthetic data, no body read)
Rocky: "Have you check the code base and make sure it is right? Because what I worried
about is with 1000 quanta and 8 columns feeded to him for example, the amount of signatur
for an event is very limiting compared to what can be available in the real world."
Section 1 was written from reading only. Then run: the phasecyte's test files
(`test_pcll`, `test_division`, `test_composer`, `test_pcll_manifold`, `test_response`):
62 pass. And a probe with the learner's own math (`receptor.quantize`, the matched filter
of `_margins`, `try_divide`):
- **The NUMBER of signatures is not the limit.** 8 columns, noise 40 pockets: 1,024
  classes told apart .999, 4,096 classes .995, the same as the nearest mean on the raw
  values (.999, .996). One moment's margin with 8 columns has a ceiling of 4.0 (81
  columns: 12.7); with clean classes no member fell under the gate's floor.
- **The FORM is the limit.** A signature is one centre and one width per column, the
  columns independent. Two classes that differ only in how two columns go together
  (x1 = x0 against x1 = 1000 − x0): .48, chance. Two classes of two modes each (both low
  or both high, against one low and one high): .47, chance; division does find the two
  modes in each. The reader's kind of quantity (memory less 100 a thing held, balanced):
  two signatures .91–.92, the best cut on memory alone .83, a rule on the pair 1.00.
- **One frame for all columns.** With one column 50–100 times the others, the other
  seven fall in pockets 0–20 of 1,000. Read in the code, not measured on a body: her
  feelings ride channels 141 / 142 at up to 3.0 while her other body-sense columns lie
  in −1..1 (`fetal.py`), so a strong feeling halves the pockets every other continuous
  column gets in that moment, and her canonical frame gives them about half the circle.
- Nothing at all for time: a signature is of one moment. An event that is a sequence has
  no signature (the sense of change sees one step).

## 3. Rocky's question on how she is fed (s078; answered from the records, nothing run)
Rocky: "It means that we requires different way to feed it with information isn't? For
example you erly curricula on teaching it to talk to QWEN and talk to you or check
wikipedia probably not suitable for its architecture?"
Chloe's answer, hers: yes for the FEED, not shown for the ORDER of teaching. Language
reaches her as 64 numbers taken from Qwen's hidden state (`vee_body.py`,
`HiddenStateSense`): a dense code whose meaning lies in how columns go together, the form
section 2 reads at chance. The records agree in part: blurred ears put nearly every
sentence in its own class (§25.2: .01); a plain class mean on the same numbers beat her
ear on unheard wordings (§16.7: .92 against .72); correction does not separate a near
question from a known fact (§16.8: .15–.33). Against it: with richer material and the
fourth organ her ear reached the control (§16.8 `gated`: .92 / .92). The body sense's
columns each mean something alone, and that is where she has done best. Not tested: that
the dense code is the cause. Proposed, not drafted: a toy-leaf comparison of the same
sentences fed as the 64 dense numbers against a feed whose columns each mean one thing
(rule 24: a new language sense means a new organism, his decision).

## Decisions waiting on Rocky
- **Plan §34.6, first:** (1) the shared pieces of §34.2 as the first step; the reference
  column 2.0 with a jitter, or a fixed-frame option in the core (rule 25). (2) Who says
  "failed" in his answer (a): Chloe's proposal is that both her own FRUSTRATED reading
  and the matron's word are recorded, and only the matron's word moves a label. (3) The
  order logic, image, language; each draft's own decisions (logic 7, image 8, language 7)
  when its turn comes. (4) Section 1 below, and where its read-only check goes.
- **The image draft, section 6:** patch 7x7 at step 3; the decider a plain conv net
  trained in batches (the s051 no-convolution principle set aside for it on his s078
  words); ceiling 256 classes, 3,000 images; part B in the first trial; gates G1–G3; the
  second look on a FRUSTRATED patch; `reading.py` as its own file.
- Settled in s078 and carried: (b) the top-two reading may be built, as a readout; (c)
  `unknown` is a taught class only; (e) the scanner is a phasecyte leaf, the classes hers,
  the output class plus top-two.
- **Then: is section 1 right?** If yes, Chloe proposes one read-only check before any
  draft: on the four day-70 bodies (`call_s{0..3}_court`, only read), tag her 70 kicker
  days as above, form the two tag signatures at the root, and read (a) the gap against
  its √N band, (b) the share of moments the two signatures put on the reader's side,
  (c) what she feels choosing by them, measured as the mark was (§29). The mark is
  .292 / .235; her first cut alone gave .380–.550 / .324–.462 (§32.10).
- Carried from s077, now secondary to the above: what a class made by a cut is; a cut
  tried by living it (§33, not drafted); which repair stays, canon or lived (both opt-in);
  a stricter bar for nodes made by a cut; the six things of §32.7; whether `consequence`
  in `fourth.py` (§28) stays.
- BA–BE (§26.8): the emptiness rate 96, sharp organs, feelings from the fetal stage only
  are Chloe's and wait on him; BA, BC (call 2, his two visitors), BE open.
- AA–AE (§25.7): the target's wording; the gates' rows.
- A, B, C (s074, §24.5): per-organ treatment; Xofie herself (held); delete the §24
  throwaways. Z, W, X, V, T, Q, R, S, F1–F5: as in the s074 handoff (`ac34bfb`).


## Open / not diagnosed
1. Everything under "Not known" in section 1.
2. What her discrete columns 16–23 are, that they decide her class groups (§32.10).
3. Whether the gap between forward path and back-fill matters in the ear and the sense of
   change (their coherence cells are tried on canonical pockets and lived in the
   per-moment frame): not checked. Xofie's own organs were not read.
4. Whether empty classes shape learning; why Weiss stopped; why the fold (§11.12) did not
   earn a place; from s074: the blurred ear's first division failing in a third of raisings.

## NEXT (s080)
1. Rocky reads plan §34 and the image draft. Nothing is built before his signature (rule
   4). On his yes to §34.2: add the row for `trioron/pcll/reading.py` to spec §9.15, write
   the reading and its test, write the synthetic check as a toy-leaf script, run it on
   four seeds, bring every row to him as it is.
2. Then logic (`docs/design/router_drafts/logic_s078.md`), then image, then language, each
   with its gates fixed by him before it runs.
3. If he says yes to the check of section 1: the mark's procedure with any given class
   function is the `minds` loop of `fetal_choose.py` (rows of `needs`); her pockets are
   `m.pockets_of(body.seen("soma", body.part("soma", X)))`; tags from `felt_of` and the
   acts as in `respond()`; signatures are mean phasors
   (`torch.exp(1j·2π·q/1000).mean(0)`); the gap test is `Resolver.resolve` in
   `trioron/pcll/resolve.py`.
4. To repeat a s077 read: `AIM=1 VEE_HOME=outputs/incubator/copies/call_s0_resp3_canon
   python3 experiments/incubator/fetal_choose.py read`. The search alone, read-only:
   `VEE_HOME=outputs/incubator/copies/call_s0_court python3 experiments/incubator/cut_probe.py`.
5. Carried: the manual's phasecyte line; `mixed.py` (1,666 lines) over the 500-line
   discipline; the plan file is now about 3,670 lines and wants splitting; guards.

## Carried state (details in the plan; s077 handoff at `8fa3774`)
- **The target (Rocky, s075):** a class is a distinction that directs a response. Her old
  world held no call that needs a class; a world with call 1 (fullness and emptiness) was
  built (§26) and is a test: one class fails on every seed.
- **Choosing (§27):** ledger of 96 moments, 2 standard errors, aimed urges: she is level
  with the best fixed habit (.426 / .392); 20 plain classes do as well as hers. **The
  classes are the limit (§29):** two given classes reach .292 / .235; the reader .214 / .181.
- **§28, §30, §32 (s075–s077):** division judged by consequence, one kind of class, the
  response rule with its two repairs (canon .478 / .362, lived .462 / .378): none reaches
  the mark. Her first cut's column alone reaches it on the two seeds where the search
  finds the reader's cut (§32.10); on the other two the search finds another cut (§32.11).
- **Embryo / fetal / birth:** Xofie passed the old fetal gate at day 70 and is held there;
  birth (§16) was tried on copies only, gate not passed. Rulings: no death, no staged
  punishment; she must feel uneasy.

## Standing rules (carried)
- `docs/design/matron_rules.md` binds the matron. In role with an organism, no word of
  simulation until Rocky says so. Never batch-train an organism. A stage is entered only on
  Rocky's yes, stage file changed by hand. Gates are not relaxed. Every gate carries a plain
  control. One organism on one seed is said to be so.
- Incubator organism: no parameter cap, 85 % of host RAM, swap excluded; benches / CI keep
  50 K. Paper is repo-only. Helper budget ≤ 50 % of the weekly limit (none in s079; the s078
  handoff said none for s069–s078, which does not square with its three helper drafts).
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
- Tests (`python3 -m pytest tests -q`, 70 s), as last run in s077: 175 pass; four v2 tests
  fail as before (`test_learning.py::TestCredit` two,
  `test_lifecycle.py::TestGrowth::test_growth_trigger_logic`,
  `::TestDreamCycle::test_dream_locks_eligible_cells`). Not run in s078 or s079.
- Environment: Qwen GGUF at `~/models/qwen2.5-1.5b-instruct-gguf/`; Simple-Wikipedia ZIM at
  `~/data/wikipedia/`; Aidos philosophy at `~/project-aidos/docs/aidos_philosophy.md`;
  Python 3.10.12, torch 2.11.0, WSL2.

## DO-NOT-COMMIT carries (unchanged since s034, LEAVE THEM)
`trioron/bases/developmental.py`, `trioron/lifecycle/developmental.py`,
`trioron/viz/export.py`; `.claude/`, `runs/`, `archive/runs/`, `trioron/legacy/outputs/`,
`notebooks/` checkpoints, output PNGs / uncommitted logs untracked; `outputs/data/**` caches.

---
History pointers (no dated archives): s078 at 88d43d5; s077 at 8fa3774; s076 at ec17356; s075 at aa9d49b;
s074 at ac34bfb; s073 at abbab3f; s072 at c8b0022; s071 at 10e0003; s070 at 0247e27; s069 at 05a3ef1;
s068 at fc11bd9; s067 at d22ebd2; s066 at b7aff0e; s064 at e67b6ce.
