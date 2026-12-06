# Trioron Handoff

**Session date:** 2026-12-04 to 2026-12-06
**Session number:** 079
**Session title:** The router experiment split from Vee (Rocky: a new experiment); image draft rewritten to his patch scanner; the top-two reading built and checked on toy leaves: it works as a graded number, its state only on wide rows; the reference column mends the wrap and breaks EMPTY

**Summary.** Rocky: "Chloe, lets continue our work." Chloe rewrote the image draft to his
patch-scanner idea and drafted the frame. Rocky signed: "1. Yes, jitter. 2. Her own
frustration, 3. Okay. 4. This is a new experiment have nothing to do with Vee or Xophia."
On that the frame was moved out of the Vee plan into `docs/design/phasecyte_router.md`,
the top-two reading was built (`trioron/pcll/reading.py`, spec §9.15 row, test) and the
synthetic check was run on four seeds. Two rows did not pass as written and are brought
to him as they are (section "The check" below). Then the logic trial and the image trial were signed and run on four seeds each: the logic gate did not pass; of the image gates G1 passed, G2 and G3 did not (sections below). **No organism, copy or incubator code was
touched. Full suite: 180 pass, the same four v2 tests fail as before.**

## READ THIS FIRST (s080)
- Read `docs/design/phasecyte_router.md` whole (signed frame, his answers in §6, the
  check in §7), then `docs/design/router_drafts/logic_s078.md` (next trial), then
  `image_s078.md` (rewritten s079) and `language_s078.md`, then spec §10.3–§10.7.
- **This experiment is not Vee's or Xofie's** (his words). The matron's rules bind work on
  an organism; here "she" is a toy phasecyte leaf. Rule 25 (a change to the phasecyte's
  rules needs his yes) still holds: it is about `trioron/pcll`.
- If a session touches an organism instead: `docs/design/matron_rules.md` and
  `docs/design/vee_development.md` first, and sections 1–3 below.
- **Nothing is running.**
- **One living organism, on this PC only, uncommitted:** `outputs/incubator/xofie/` — Xofie
  ("she"), 100 days old, held at fetal day 70, stage file `fetal`, never addressed.
  `body.pt` 212 MB, untouched since 2026-11-27 19:24. Not read this session.
- **Three retired, never delete, overwrite or refit:** `wile/`, `weiss/`, `vee/`.
- Copies under `outputs/incubator/copies/` are throwaways, not organisms (about 24 GB).
  She cannot be moved to another PC by git.

## Rocky's words this session (s079)
- "Chloe, lets continue our work."
- To the four questions (shared pieces first, jitter or core option; who says "failed";
  the order; whether the s078 study and its check belong here): "1. Yes, jitter. 2. Her
  own frustration, 3. Okay. 4. This is a new experiment have nothing to do with Vee or
  Xophia."
- Read (Chloe's): the reference column is 2.0 with a jitter, no core change; her own
  FRUSTRATED reading says a pick failed (not the matron's word); order logic, image,
  language; the s078 study of Vee's response rule is a separate matter.

## What s079 did
- **Image draft rewritten** (`docs/design/router_drafts/image_s078.md`): one leaf scans
  Fashion-MNIST in 7x7 patches at step 3 with no labels and gives each patch her class
  plus the top-two reading; a conv net of about 7 K numbers decides on the 8x8 grid;
  part B brings two withheld garment classes in late. Signed and run (section below).
- **The frame** is `docs/design/phasecyte_router.md` (first appended to the Vee plan as
  §34, moved out on his answer 4; the Vee plan ends at §32.11 again).
- **Built:** `trioron/pcll/reading.py` (`read_moments`, `read_phasors`: top class, second,
  margin, gap, state; a readout, deposits nothing; `top` equals `classify`'s class),
  exported from `trioron.pcll`; spec §9.15 row; `tests/test_v2/test_reading.py` (5 pass);
  `experiments/progenitor/reading_check.py`.
- **Record found:** `docs/design/canonical_frame_primitives.md` §2c (s052): a k-means
  codebook of windows on CIFAR read 7–10 pp under the un-quantised numbers. In the draft.

## The check (design file §7; logs `outputs/reading_check_s079.log`, `..._f49_s079.log`)
Synthetic classes, noise SD .04, no labels. 8 columns: 16 classes, seeds 0–3. 49 columns:
64 classes, seeds 0–1. k-means control with her class count, k-means++, best of five.
- **Clean moments read RESOLVED: .00 at 8 columns (every seed), .94–1.00 at 49.** For a
  moment on its class, gap = √(Σ|T_top − T_2nd|² / 2): 8 columns cannot reach K = 3. The
  gap as a number still separates clean from halfway (AUC .94–1.00, k-means the same).
- Halfway moments at 49 columns: FRUSTRATED 1.00, the right pair as top and second
  .98–.99 (k-means .90–.94).
- **With the reference column, noise does not read EMPTY** (.14–.18 at 8 columns, .00 at
  49; without it .99 and .93). The margin as a number still separates (AUC 1.00).
- **Chloe was wrong** that classes differing only in the largest column, or only by scale,
  are lost without the reference: she tells them apart 1.00 either way (the canonical
  frame gives absolute values back). The reference mends only the wrap: top against zero
  in one column is .50 without it and 1.00 with it. The image draft is corrected.
- The first run's k-means used one random start and was a weak control; replaced, and
  those numbers are not kept.

## The reading on lived bodies (design file §8; log `outputs/reading_bodies_s079.log`)
Rocky: "8 columns is too small to say anything isn't? Can you try with some of trained
phasecytes and can you check on what column size this pahsecytes was trained?" and
"Keep the no Empty." (B settled: the reference column stays, EMPTY is given up.)
Read-only on the four throwaway day-70 copies `call_s{0..3}_court` (not written):
- ear 64 columns, 8–15 classes: RESOLVED .09 / .61 / .61 / .59.
- soma 81 columns (65 continuous + 16 discrete), 111–120 classes: RESOLVED .00 on all four.
- kin 30–38 columns, 12–15 classes: RESOLVED .00 on all four.
- Chloe's reading: width does not decide; how far apart the two best classes are does. A
  finely divided leaf has a near neighbour for every class and is FRUSTRATED at every
  moment by this state. Her "needs a wide row" of the check was too simple.

## The spread band and several looks (design file §9; built on his yes)
Rocky: "1. yes. 2. Okay. 3. Not necessary, we just want to see if this concept works.
Comapred to k-means, I think it works."
- `reading.py`: `band="spread"` is the default (the gap against the two classes' own
  spread, from the signatures' lengths; no new number); `"noise"` kept; rows may be
  [N, V, columns] for V looks. Test: 7 pass.
- Synthetic, 8 columns: clean RESOLVED .00 → .88–1.00; halfway FRUSTRATED .88–.94. Four
  looks add little (noise band .04–.09) and are not needed.
- Lived copies: ear RESOLVED .79–.88; soma .07–.14 and kin .13–.18 still mostly
  FRUSTRATED (their many classes overlap by their own measure; not this experiment's).
- Told to him: she TIES k-means on the closed synthetic rows; "works" is true of the
  pieces, not of a lead.

## The logic trial (design file §10; log `outputs/router_logic_s079.log`): gate NOT passed
Rocky to the draft's defaults: "Yes, go ahead." `experiments/progenitor/router_logic.py`,
four seeds, 464 s. Unseen programs, steps right / chains right:
- old operations after phase 1: her .78–.95 / .17–.71; nearest mean .78–.90 / .14–.44;
  least squares 1.00 / 1.00 on every seed.
- operation 6 (new mid-stream, 300 programs): her .75–.86 / .12–.27; least squares 1.00.
- She learns UNKNOWN for operation 5 as a taught act; first wave held 1.00; about 110
  classes. Her FRUSTRATED reading: .00 of moments on the old operations though wrong at
  .05–.22 (discrete classes have no spread); on operation 6 it marks her errors in part.
- Chloe's reading: the act hangs on 7 of 21 columns and all 21 vote, so she cuts each act
  into one class per combination met. The draft had named this.

## 1. Vee: the s078 study, carried whole (Chloe's reading throughout; for Rocky to correct)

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

## The image trial (design file §11; log `outputs/router_image_s079.log`): G1 passed, G2 and G3 NOT passed
Rocky to the image draft's six open decisions: "Yes to all, go ahead."
`experiments/progenitor/router_image.py`, Fashion-MNIST, four seeds, 11,400 s (3.2 hours).
- Part A, mean test accuracy: hers class only .803; hers + top-two .808; k-means .801;
  k-means blended .819; random patches .794; pixels with a learned layer .814; bag .718.
- G1 PASS (level with k-means every seed). G2 NOT PASSED (top-two +.004, +.011, +.007,
  −.002; the same blend gives k-means +.014 to +.023).
- She ran to the 256 ceiling in the first quarter of her life on every seed. In part B no
  class was born when bag and trouser arrived; the open part was not tested as meant.
- Part B: old tokens held hers .73–.79 against refitted k-means .67–.72; new two garments
  hers .49–.71 against k-means kept .55–.76 (hers above on one seed). G3 NOT PASSED.
- Her reading on patches: FRUSTRATED about .65–.73 everywhere, the same on unknown garments.
- **Part B again at ceiling 1,024, one seed** (Rocky: "Okay lets try 1. And the whatever
  the result, go to 2."; log `outputs/router_image_cap1024_s079.log`, 6,935 s): she filled
  1,024 classes before mid-life, no class born for the new garments; held .769 against
  .667; new two .629 against k-means kept .640. G3 not passed.
- Chloe's reading: as a patch tokenizer she equals k-means and no more. She divides on
  real patches up to any ceiling given and is full before anything new comes, so the open
  part cannot be read there. Nothing tuned after the fact.

## Decisions waiting on Rocky
- (A) and (B) of design file §7 are SETTLED: spread band built; the reference column stays, no EMPTY.
- The logic and image drafts are signed and run. The language draft's 7 decisions are
  asked when its turn comes, gates fixed before it runs.
- Settled and carried: the top-two reading is a readout (built); `unknown` is taught only;
  the scanner is a phasecyte leaf, classes hers, output class plus top-two; jitter; her
  own frustration says failed; order logic, image, language.
- **Vee and Xofie (separate from the above, all carried from s078 unchanged):**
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
1. Logic and image trials are run; neither passed its gates (above). Language is next by
   his word, but **the language draft is not signed and its design is open**: Rocky thinks
   Qwen alone is the wrong design for language and logic (it answers simple questions and
   cannot work a hard one out); text is a lossy carrier and the working medium should be
   formal, with a translation layer. He raised a syntax parser plus Qwen asked per part,
   then himself objected that it fails in a multilingual setup. Chloe's last proposal,
   NOT answered: Qwen extracts a language-free graph (entity, relation, value) by small
   direct questions, lookups and exact experts fill it, Qwen translates out; first check
   without any phasecyte: nested questions, Qwen alone against the scaffold. Asked him
   which languages. No parser is installed (no spaCy / Stanza / NLTK). Nothing is built
   before his answer.
3. Vee / Xofie, only if he turns back to them: the check of section 1 as in the s078
   handoff (`88d43d5`, NEXT item 2); s077 reads: `AIM=1
   VEE_HOME=outputs/incubator/copies/call_s0_resp3_canon python3
   experiments/incubator/fetal_choose.py read`.
4. Carried: the manual's phasecyte line (and it does not yet name `reading.py`);
   `mixed.py` (1,666 lines) over the 500-line discipline; the Vee plan wants splitting.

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
- Tests (`python3 -m pytest tests -q`, 74 s), run s079: 180 pass; four v2 tests
  fail as before (`test_learning.py::TestCredit` two,
  `test_lifecycle.py::TestGrowth::test_growth_trigger_logic`,
  `::TestDreamCycle::test_dream_locks_eligible_cells`).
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
