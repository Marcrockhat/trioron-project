> DRAFT by a helper, s078 (2026-12-04), for Chloe to combine. NOT signed by Rocky, nothing built, nothing run.
> Combined reading and the decisions: docs/handoff/HANDOFF.md (s078) section 4.

# DRAFT: logic by routing (the phasecyte as controller of a chain of experts)

Status: design only, by a helper for Chloe, s078. Nothing built, nothing run, no organism read.
Only one 1-line snippet was executed (`quantize` on a 5-number row). Not signed. Toy leaves only.
"read (file:line)" = read in code or text; "guess" = not checked.

## 1. What exists and can be reused

- Toy leaf: `PhasecyteLeaf(sense, genesis_pool, seed, group, window=, class_cap=None, manifold=True,
  composer=True)` read (trioron/pcll/nest.py:40-64). Fed a stream with optional labels per row:
  `leaf.mixed.observe(X, labels=[...]); leaf.sub.end_task()` read (experiments/incubator/composer_probe.py:48-51;
  trioron/pcll/mixed.py:262-296).
- Reading without deposit: `mixed.classify(x, k_reject)` gives (class, margin) per row, class −1 = "belongs
  to nothing I know" read (mixed.py:1636-1648). This is the per-moment EMPTY.
- The label a class holds now: `leaf.member_names()` read (nest.py:82-97). Labels as evidence:
  `_supervise` moves a labelled row to the best class whose majority has its label, never invents a
  class read (mixed.py:681-730); a majority is trusted after 3 labelled deposits read (labels.py:224).
- Three states: `Resolver.resolve` (EMPTY / FRUSTRATED / RESOLVED on the top-two gap) read
  (trioron/pcll/resolve.py:81-105). In `mixed.py` the three statuses are per PERIOD and mean growth
  read (mixed.py:370, 431-432), not per moment. A per-moment FRUSTRATED is not returned by `classify`
  (only the best class is kept, mixed.py:545-580); it can be computed outside from `templates()`
  (mixed.py:1632) and `_evidence` (mixed.py:528) with the gap rule of resolve.py:95-98. Reading only.
- Quantiser: per moment, lo = min(row, 0), hi = max(row) read (trioron/core/receptor.py:32-39).
  Columns with 8 or fewer distinct values become discrete labelled lines at genesis, frame-free
  read (trioron/pcll/progenitor.py:74, 249; mixed.py:319 "Discrete labeled lines are frame-free").
- Layout: mirror 108:124, memory 124:140, "exactly zero until the organ exists"; a change means a new
  organism read (trioron/organs/layout.py:10-18). Planned for stage 5 read (docs/design/vee_development.md:201-202).
- Precedent, act put in the row and labelled by what followed: `expect_probe.py act` read
  (experiments/incubator/expect_probe.py:27-33, 95-103). Result: NOT passed, leaf .33-.36, k-means .46
  read (vee_development.md:2095-2117). This draft avoids that form (see 2, "form B").
- Expert candidates: gradient trioron leaf `Seeded(width, n_out, interior_cells=hidden, nonlinear=True)`
  read (nest.py:205-207); Qwen wrapper `Reflex`, about 1.8 GB and 21 tok/s read
  (experiments/incubator/reflex.py:41; docs/design/incubator_matron.md:58-59).
- Time and working memory elsewhere in the repo: Axis 7 is a proposal for the gradient substrate
  (recurrent gene, mnemonic trace), not for the phasecyte read (docs/design/temporal_axis_v7.md:1-110);
  `trioron/phenotype/recurrent.py:39` is the within-pass unroll. The incubator design names this
  draft's target already: S3 "a value written in step 1 is used correctly in step k", S4 "organism's
  stepwise chain over crisp state" read (incubator_matron.md:517-518). No phasecyte reasoning probe
  exists (guess, from grep of experiments/incubator and experiments/progenitor).

## 2. The design

**Task family: a chained program on a ring of 5.** A problem is a start value v0 in {0..4} and a
program of 2-4 operations from {+1, +2, double, negate} mod 5; the answer is the final value. The
same structure as a multi-hop question ("the owner of the mother of X"): each hop is one function on
a small set, so relation tables or Qwen can replace the arithmetic later without changing her side.

Why this and not transitive ordering or syllogisms: there the step itself is "which premise shares a
term with what I hold", an equality between columns, which she reads at chance (HANDOFF s078
section 2: .48). In a chained program the state after each step is a few crisp symbols, and who to
ask next can be read from single columns.

**Acts (a class's name):** FETCH, E1 (+1), E2 (+2), E3 (double), E4 (negate), ANSWER; G in arm 2.

**Experts.** Four specialists, each a 5 -> 16 -> 5 network (about 180 numbers) or a `Seeded` leaf of
the same size, trained before the trial on its own operation only; each applies its operation
whatever is asked. FETCH is not a network: the harness reads the next operation of the program and
writes it. G: one 10 -> 16 -> 5 network trained on all four with few examples, to be right about
.7-.8 per step (guess; to be set and reported). At this size an expert is a table; the trial is of
the loop, not of the experts.

**Her row at every moment: 32 columns, the two reserved blocks of the layout, nothing else.**
Each column is one statement; the one that holds reads +0.5, the others −0.5; "nothing there" reads 0.
- memory 0-4: the value held is 0 / 1 / 2 / 3 / 4.
- memory 5-9: the operation waiting is +1 / +2 / double / negate / a fifth kind never taught. All 0
  when none is waiting.
- memory 10: the program has ended (+0.5) or not (−0.5).
- memory 11: the last expert's own confidence, 3 steps. 12-15: zero.
- mirror 0-6: what she did the moment before (all 0 at first). 7: the matron said no to it. 8-15: zero.
With only such levels every column has 3 or fewer distinct values, so genesis should make them
discrete lines (guess that it does so for all; read: progenitor.py:74). If a continuous column is
added later, two fixed columns at −1 and +1 pin the frame: [−1, 1, −.5, .5, 0] quantises to
0, 1000, 250, 750, 500 (run, one line; read: receptor.py:36-39).

**The loop.** Moment t: the harness builds the row; she is read with `classify`; the name of her
class is the act; the harness carries it out and WRITES BACK: FETCH fills memory 5-9 or sets 10;
an expert replaces memory 0-4 with its result, clears 5-9, sets 11; the mirror is set to the act.
Then moment t+1. A 3-step program is 7 moments (fetch, expert) x 3 + ANSWER.

**Stop.** ANSWER is an act like the others; she must come to choose it when memory 10 is on. A hard
limit of 2 x steps + 4 moments ends a chain that has not answered; it is counted as a failure.

**The three states, per moment.**
- RESOLVED: her top class leads; its act is carried out.
- FRUSTRATED: the top class and the best class of ANOTHER act are inside the gap band. Both are
  asked. If their results agree (the harness compares; she cannot, it is an equality between
  columns) the result is written. If not, the first trial stops the chain as "undecided"; later
  stage: FETCH again (a second reading of the operation) at most twice.
- EMPTY: the margin is under the floor, or the class has no name. She says "I do not know" and the
  chain ends. The fifth operation exists to test this: abstaining there is right, an answer is
  confabulation.

**Where this does NOT fit her, plainly.**
- Finding which operation is next is an index into the program (a relation, and a sequence). She
  does not do it; FETCH does. She holds no program and no history beyond what is written in the row.
- For routing she needs only memory 5-10 and the mirror. The value (memory 0-4) is carried between
  experts by the harness; in arm 1 it is irrelevant to her and only adds columns that vary inside a
  class. It matters to her only if an expert is wrong on some values (stage 3), and then every
  (operation, value) pair is its own mode: 20 modes for 4 x 5, growing as the product.
- "The act was right iff it matches the operation" is a relation between columns. If the act is put
  in the row and the label is right / wrong (form B), a class is many-moded; the precedent failed
  (vee_development.md:2095). So the label names the act (form A, section 3).
- A dense result (Qwen's hidden state) cannot be written back. Only crisp symbols can; a text
  answer from Qwen must be parsed to a symbol by the harness.

## 3. How she is taught, as a stream

- One moment = one row, her act, the matron's word. The row is deposited AFTER the word, in sittings
  of 48 moments (`observe` takes labels with the rows, mixed.py:262), never as a batch, nothing frozen.
- The matron watches each step and says yes or no to what the act brought (the right value written;
  FETCH when nothing was waiting; ANSWER when ended and the value right). Yes: the row is deposited
  with the label of the act she took. No: the row is deposited without a label, mirror 7 is set, and
  she tries again at the same step; an act already refused at this step is not repeated. A class
  with no name acts by a random untried act (the kicker).
- Order (rules 19, 22): wave 1 programs of +1 only, then +2, double, negate; then mixed programs of
  2, 3, 4 steps. The first wave is read again at the end and reported separately.
- She is never told: which expert was right when she was wrong; what any operation means; the true
  value or the final answer; how long the program is; that a fifth operation exists.

## 4. The smallest first trial

- Data: wave 1-4, 150 single-operation programs each; then 600 mixed programs (lengths 2-4). About
  8,000 moments lived. Unseen: 400 mixed programs of the four operations, and 100 holding the fifth.
  Genesis pool: 480 rows from wave 1 run by a random router (as composer_probe.py:48 takes X[:480]).
- Arms: (1) four specialists, clean rows; (2) plus G, with one specialist removed for one operation,
  so a known operation has only a weak expert.
- Read on the unseen programs, per seed, seeds 0-3: step routed right; whole chain right by length
  2 / 3 / 4; moments used per chain; chains ended by the hard limit; on the fifth operation: said
  "I do not know" / answered; first-wave routing at the end; classes, and classes with a name;
  share of moments RESOLVED / FRUSTRATED / EMPTY.
- Controls, in the SAME loop on the SAME rows and the SAME yes / no words:
  a. the expert alone, no router: G on the whole program; and each specialist alone;
  b. a random router (uniform over acts, same hard limit);
  c. nearest mean per label on the 32 numbers, kept as a running mean;
  d. k-means with as many groups as she has classes, a group named by its members' labels;
  e. a linear method (least squares, one against the rest) fitted on the labelled rows lived;
  f. the oracle router (the ceiling the experts allow).
  For EMPTY, c-e get a distance floor set on lived rows; reported with and without.
- Said beforehand: c, d, e should be near the oracle on arm 1 (routing was made readable from single
  columns on purpose). A pass = not under them by more than .05, and abstaining on the fifth operation.
- Cost (guess): experts seconds; one leaf life of 8,000 moments at 32 columns a few minutes; 4 seeds
  x 2 arms under 30 minutes of one CPU process, under 1 GB. Not measured.

## 5. Not known, risks, Rocky's decisions

Not known:
- Whether classes named by act form at all: all 32 columns vote, and value and mirror columns vary
  inside one act. Division may slice each act into many small classes (still routed right if each
  gets its name, but 3 labelled deposits are needed per class).
- How a toy leaf treats columns that are 0 for "nothing there": the organs' silence handling
  (layout.py:24) is not in `PhasecyteLeaf` (guess). A column that never varies may be judged starved
  at genesis (progenitor.py:144), and the fifth-operation column never varies in life.
- Whether the per-moment gap band means anything at 32 columns: the margin ceiling is √(2·32) = 8,
  the gate floor .6 of it (mixed.py:576-600), so little room between "leads" and "ties".
- Whether an unseen operation falls under the floor: its row differs from a known one in 2 columns of 32.
- Labels arrive only on a yes, so a state she always gets wrong is never named.

Risks: the task is a lookup on six columns, so a pass shows the loop works, not that she reasons;
form A's "yes" carries the act's name, more than right / wrong alone; fetching, comparing and
parsing sit in the harness, which may be where the logic is.

Rocky's decisions:
1. The task family (chained program on a ring; or relation tables from the start).
2. Form A (label = the act that was right) or form B (act in the row, label right / wrong; failed in s074).
3. EMPTY as a threshold here, against rule 20 ("I do not know" is a learned reply): allowed on a toy?
4. Computing a per-moment FRUSTRATED outside `classify`: a reading, or a change under rule 25?
5. Whether the matron speaks at every step (this draft) or only at the end of a chain.
6. Whether tables may stand in for experts in trial 1, and when Qwen enters as an expert.
7. Whether the 32 columns should be exactly the layout's mirror and memory blocks (a later organism
   born with them, rule 24) or a free toy layout.
