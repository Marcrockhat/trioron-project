# Trioron Handoff

**Session date:** 2026-12-04
**Session number:** 078
**Session title:** Study and re-framing, nothing built: the phasecyte read again and probed; she is a growing router; three helper drafts (logic, image, language) of her as a router around expert networks, combined; decisions wait on Rocky

**Summary.** Rocky: "I think we stumbled in a no proggress loop ... see the plcc again".
Chloe read spec §10, the design of record and `trioron/pcll/`, then ran her test files (62
pass) and a synthetic probe. Findings, Chloe's: (1) the response rule of s075–s077 is an
ordinary statistical learner grafted on her, and its three faults are one seam; (2) the
number of signatures is not her limit, their form is (no relation between columns, no
time, one frame for all columns); (3) the dense language feed is the form she reads
worst. Rocky then named her: "So basically it is a smart router?" and asked how to use
that for logic, images and language, by helpers, taught matron-style. Three helper drafts
are in `docs/design/router_drafts/`; section 4 combines them. **Nothing was built, no
body was read, no plan section was written; the full suite was not run.**

## READ THIS FIRST (s079)
- Read `docs/design/matron_rules.md`, then sections 4, 2 and 1 below, the three drafts in
  `docs/design/router_drafts/`, then spec §10.3–§10.7 and
  `docs/design/receptor_period_frustration.md` §5–§7 and §10 (its last item), then
  `docs/design/vee_development.md` §32.9–§32.11, §29.
- **Nothing is running.**
- **One living organism, on this PC only, uncommitted:** `outputs/incubator/xofie/` — Xofie
  ("she"), 100 days old, held at fetal day 70, stage file `fetal`, never addressed.
  `body.pt` 212 MB, untouched since 2026-11-27 19:24. Not read this session.
- **Three retired, never delete, overwrite or refit:** `wile/`, `weiss/`, `vee/`.
- Copies under `outputs/incubator/copies/` are throwaways, not organisms (about 24 GB).
  She cannot be moved to another PC by git.

## Rocky's words this session (s078)
- "I think we stumbled in a no proggress loop in our project. I'd like you to see the plcc
  again and studying on how it works. Because this is not a normal Neural Network nor
  Gradient learning." ("plcc" read as PCLL, the phasecyte.)

- "So basically it is a smart router?" Then, to Chloe's "her classes pick who responds":
  "Now that's better. But how to use this? Can it route things for example to build logic
  conclusions? By reouting it to multiple transformer network or identify image by
  reouting to convolution network and re-analysis the output agaian?"
- "Logic, image, and languange. Since you can easily become saturated due to heavy session
  can you dispatch agents and then we combine the results? Because this will be a matron
  style teaching in the end isn't?" And: "I just want to avoid drift."
- His questions on the codebase check and on feeding are quoted in sections 2 and 3.

## 1. The study (Chloe's reading throughout; for Rocky to correct)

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

## 4. She as a router around expert networks: three helper drafts combined (s078; DRAFTS, not signed, nothing built or run)
Rocky's frame: she does not reason, see or speak; expert networks do; she picks who is
asked next and when to stop; the expert's result is read back by her; she is taught by
the matron on a stream. Drafts (helpers read the code only): `docs/design/router_drafts/
{logic,image,language}_s078.md`. What follows is Chloe's combination; claims about the
code are the helpers', checked by Chloe only where she had read the same lines.

**The same five things came back from all three:**
1. **Her three states are not there per moment.** In `mixed.py` the status is per period
   and means growth (lines 370, 431); `_margins` keeps only a moment's best class
   (545–575), `classify` can refuse (1636). "Two fit equally" for ONE moment needs a
   top-two reading built from `templates()` and the gap rule of `resolve.py`. Chloe had
   read these lines: true. Whether that is a readout or a change of her rules is rule 25.
2. **"I do not know" by a floor conflicts with rule 20** (a learned reply, not a
   threshold). The drafts keep `unknown` as a taught class and leave EMPTY to Rocky.
3. **The frame.** The quantizer is per moment: the largest column is always pocket 1,000
   and deposits nothing, so a bare row of scores loses its winner; and the circle wraps
   (a score of .97 sits beside .01). Patch without touching the core: one reference
   column above every score. Clean fix: a fixed-frame option in the core (rule 25).
4. **The label is the name of the act or destination**, deposited with the row after the
   matron's word, and the matron must say yes as well as no (corrections alone name a
   class by its mistakes). She is never told which expert was right or the true answer.
5. **On a closed task she should only tie the plain controls.** Her worth is growth:
   something new mid-stream, with nothing retrained. Each trial needs that open part, or
   a pass shows the loop and not her. She cannot remember what was already tried: the
   harness carries it.

**Each draft in a line:**
- **Logic:** chained programs on a ring of 5 (2–4 operations); her row is the 32 reserved
  numbers (working memory 16, mirror 16), each one statement; four table experts, FETCH,
  ANSWER; one operation never taught, to test "I do not know". About 30 minutes of CPU
  (guess). Ordering and syllogisms were rejected: their step is an equality between
  columns, which she reads at chance.
- **Image:** Fashion-MNIST; a frozen conv net of about 6 K numbers gives 10 scores; her
  classes are patterns of its doubt; two specialists; at most 2 hops; part B brings in
  two withheld classes mid-stream. Under 1 hour of CPU (guess). Conflicts with the s051
  no-convolution principle (`docs/design/retina_phasecyte.md`) and with rule 12 (she does
  not grow the specialists).
- **Language:** text as about 30 columns that each mean one thing (Qwen's yes-probability
  on about 16 fixed questions, plus written-form flags) against today's 64 dense numbers,
  on the same sentences, in `form_ear_probe.py`'s harness; destinations `fact`,
  `ask-qwen`, `look-up`, `unknown`. About 1 hour of Qwen once (guess). Cautions: the dense
  code is not shown to be the cause; a hand-written panel can leak the answer into the
  columns.

**Chloe's proposal for the order (not signed):** first the two things all three need,
on a toy leaf: the top-two reading for one moment and the frame (item 1, item 3). Then
logic (cheapest; no conv, no Qwen), then image part B, then language.

## Decisions waiting on Rocky
- **The router frame (section 4), first.** (a) Is "her classes pick who responds" the
  target, replacing §25's "direct a response" or beside it? (b) The top-two reading per
  moment: a readout, or a rule change (rule 25)? (c) "I do not know": a taught class
  only, or also a floor (rule 20)? (d) The frame: a reference column, or a fixed-frame
  option in the core? (e) Is a conv net allowed in front of her at all? (f) The order
  proposed above. Each draft lists its own further decisions (7, 8 and 7).
- **Rocky's answers to a–f (s078, end of session; his words, then Chloe's reading).**
  - (a) "It should be her who decides then evaluate if it is the correct the decision.
    It might pick other laternative if what it pick was considered failed." Reading
    (Chloe's): she picks, the result comes back to her, she judges it, and on a failure
    she picks the next. This needs her second choice, so it needs (b). OPEN: who says
    "failed", she alone or the matron's word while she is taught.
  - (b) He asked what rule 25 is. Told: a change to the phasecyte's rules (spec §10)
    needs his yes. Chloe's view: the top-two reading changes no deposit, growth or
    status, so it is a readout; his yes is asked anyway because it is code in
    `trioron/pcll`. NOT YET ANSWERED.
  - (c) "It should be taught." Settled: `unknown` is a taught class only, no floor.
  - (d) "it is a reference column what should it be? It is probably a fixed-frame
    isn't?" Told: yes, a constant column above every value (and no value below 0) makes
    the frame the same every moment with no change to her core. Proposed value: twice
    the largest value any other column can take. NOT YET CONFIRMED. On a living
    organism the layout is fixed (rule 24), so this is for toy leaves or a new organism.
  - (e) His idea is the opposite of the draft: "she decides which aprt goes to the conv,
    so it is probably multiple triorons that feed into a cov (for example a 720x1080
    image will requires ~7000 overlapping trioron network acting like a convolution
    layer prior being feed to convolution layer." So a conv net is allowed behind her,
    as an expert. Chloe's cautions, told to him: 7,000 separate networks are a
    locally-connected layer, and the records say that did not pay (LCN topographic null;
    conv-by-emergence null; blindman bank .31 on CIFAR-100); one network stamped at
    7,000 places is a conv layer (s040: needs a shared lineage). OPEN: shared or
    separate; trioron (gradient) or phasecyte leaves; what she reads to choose where.
  - (f) "see b": the order waits on (b).
  - **Later the same session: (b) YES** (the top-two reading per moment may be built, as
    a readout). **(e) corrected by Rocky: Chloe had misread him.** His words: "in conv
    layer, you have a moving frames as an input ... We just turn the moving frames into
    a classified discreet signals instead and put that into a smaller convolution layer.
    For example instead of giving a reading of 9x9 area, it gave 'curve' as an input or
    'star' ... We will have massive trained nerve at the beginning but smaller conv
    layer for decision ... a pre-trained triorons that able to distinguish obects can be
    used as an input (even sequentially moving to scan)." Reading (Chloe's): one
    pre-trained classifier scans the image patch by patch and gives each patch a class;
    the grid of classes is the input of a small conv net that decides. Here she is a
    sense (a tokenizer), not a router; one scanner shared over all places answers
    Chloe's objection about 7,000 separate networks. Chloe's view, told to him: sound
    and a known shape (a codebook of patches); it fits what the s078 probe showed she
    does well (thousands of classes in few columns, found without labels, grown
    mid-stream). Cautions told: a bare class name throws away how well the patch fitted
    (pass the top-two reading too); her classes will be her own, not "curve"/"star",
    unless someone labels patches; a shape shifted two pixels is another class; a flat
    patch is stretched to full contrast by her frame (reference column); the plain
    control is a k-means codebook of the same size and on a closed set she should only
    tie it. Rocky then: "it will be phasecytes leaves" (the scanner is a phasecyte
    leaf, not a gradient trioron). **Then settled by Rocky: the classes are her own
    (found by her, not named), and her output per patch is the class plus the top-two
    reading.** Proposed first trial: Fashion-MNIST, 7×7 patches. NOT SIGNED; the image
    draft in `docs/design/router_drafts/image_s078.md` does not yet say this.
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

## NEXT (s079)
1. Rocky answered a–f (see "Rocky's answers" under Decisions). Settled: b yes (top-two
   reading, a readout); c (`unknown` taught only); e (a phasecyte leaf scans patches, her
   own classes, output = class plus top-two, a small conv net decides). Still open: who
   says "failed" in (a); the value of the reference column (d); section 1. In a new
   session (this one was heavy): rewrite `docs/design/router_drafts/image_s078.md` to
   his patch-scanner idea, then draft the whole design into the plan (a new section; the
   plan's last is §32.11) for his signature before any build (rule 4). Order once
   signed: top-two reading and reference column on a toy leaf, then logic, image,
   language.
2. If he says yes to the check: the mark's procedure with any given class function is the
   `minds` loop of `fetal_choose.py` (rows of `needs`); her pockets are
   `m.pockets_of(body.seen("soma", body.part("soma", X)))`; tags from `felt_of` and the
   acts as in `respond()`; signatures are mean phasors (`torch.exp(1j·2π·q/1000).mean(0)`);
   the gap test is `Resolver.resolve` in `trioron/pcll/resolve.py`.
3. To repeat a s077 read: `AIM=1 VEE_HOME=outputs/incubator/copies/call_s0_resp3_canon
   python3 experiments/incubator/fetal_choose.py read`. The search alone, read-only:
   `VEE_HOME=outputs/incubator/copies/call_s0_court python3 experiments/incubator/cut_probe.py`.
4. Carried: the manual's phasecyte line; `mixed.py` (~1,670 lines) over the 500-line
   discipline; the plan file is 3,587 lines and wants splitting; guards.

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
  50 K. Paper is repo-only. Helper budget ≤ 50 % of the weekly limit (none spent s069–s078).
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
  `::TestDreamCycle::test_dream_locks_eligible_cells`). Not run in s078.
- Environment: Qwen GGUF at `~/models/qwen2.5-1.5b-instruct-gguf/`; Simple-Wikipedia ZIM at
  `~/data/wikipedia/`; Aidos philosophy at `~/project-aidos/docs/aidos_philosophy.md`;
  Python 3.10.12, torch 2.11.0, WSL2.

## DO-NOT-COMMIT carries (unchanged since s034, LEAVE THEM)
`trioron/bases/developmental.py`, `trioron/lifecycle/developmental.py`,
`trioron/viz/export.py`; `.claude/`, `runs/`, `archive/runs/`, `trioron/legacy/outputs/`,
`notebooks/` checkpoints, output PNGs / uncommitted logs untracked; `outputs/data/**` caches.

---
History pointers (no dated archives): s077 at 8fa3774; s076 at ec17356; s075 at aa9d49b; s074 at ac34bfb;
s073 at abbab3f; s072 at c8b0022; s071 at 10e0003; s070 at 0247e27; s069 at 05a3ef1;
s068 at fc11bd9; s067 at d22ebd2; s066 at b7aff0e; s064 at e67b6ce.
