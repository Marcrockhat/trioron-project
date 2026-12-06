# The phasecyte as a sense and as a router around expert networks (s078–s079)

**Status:** sections 2 and the order of 3 SIGNED by Rocky, s079 (his words in section 6).
Each trial's own gates are fixed by him when its turn comes.
**This is a new experiment. It has nothing to do with Vee or Xofie** (Rocky, s079: "This is
a new experiment have nothing to do with Vee or Xophia."). It was first appended to
`docs/design/vee_development.md` as this file and moved here on those words. No organism, no copy
and no incubator code is part of it; "she" below is a toy phasecyte leaf.

Rocky, s078: "So basically it is a smart router?" and, to how it is used, by helpers and
taught matron-style: "Logic, image, and languange." The three drafts are in
`docs/design/router_drafts/` (`logic_s078.md`, `language_s078.md` by helpers; `image_s078.md`
rewritten by Chloe in s079 to his patch-scanner idea). This file is what is signed;
the drafts hold the detail. Toy leaves only.

## 1. The frame, and what he has settled
- She does not reason, see or speak. Expert networks do. Her classes pick who is asked
  next and when to stop; what the expert returns is laid in her row and read by her again.
  In images (his correction, s078) she is a sense instead: she scans patches, gives each a
  class of her own, and a small conv net decides on the grid of classes.
- Settled by him: the top-two reading for one moment may be built, as a readout (b);
  `unknown` is a taught class only, no floor (c, rule 20); the patch scanner is a
  phasecyte leaf, its classes hers, its output the class plus the top-two reading (e).
- His answer to (a): "It should be her who decides then evaluate if it is the correct the
  decision. It might pick other laternative if what it pick was considered failed."

## 2. Two things every trial needs, built and checked first on a toy leaf
1. **The top-two reading** for one moment: top class, second class, the top's margin, the
   gap between the two in its own noise band (the resolver's test, `resolve.py`, for one
   moment), and the state EMPTY / FRUSTRATED / RESOLVED at the resolver's K = 3. It reads
   `templates()` and `pockets_of`; it deposits nothing and changes no growth, vote or
   status. A new file `trioron/pcll/reading.py`, a row in spec §9.15 before the code, a test.
2. **The reference column:** one column held above every value (proposed 2.0 for values in
   0..1, with a jitter of .001 so genesis counts it continuous), so a value falls in the
   same pocket every moment and the largest value is no longer lost at pocket 1,000 or
   wrapped beside pocket 0. A workaround in the feed, no change to her core.
- **The check (synthetic rows, minutes, four seeds):** (i) moments of well-separated
  classes read RESOLVED on their class; (ii) moments made halfway between two classes read
  FRUSTRATED with those two as top and second; (iii) rows of noise read EMPTY; each beside
  a nearest-mean control with the ratio of its two smallest distances on the same numbers;
  (iv) two classes that differ only in their largest column: told apart with the reference
  column, at chance without it. A row of the check that fails is brought to him as it is.

## 3. The three trials, in order, each only after the one before is read
| | her row | she chooses | the open part (new, mid-stream, nothing retrained) | plain controls |
|---|---|---|---|---|
| logic | 32 columns, each one statement (value held, operation waiting, ended, last act) | FETCH, one of four table experts, ANSWER | an operation never taught: she must come to say `unknown`, taught | nearest mean, k-means, least squares, random and oracle routers |
| image | 49 pixels of a 7x7 patch + reference | nothing: she names the patch (class + top-two); a 7 K conv net decides | two garment classes enter her stream late: new patch classes, old tokens held | k-means codebook (kept, and refitted), random codebook, the same net on pixels |
| language | about 30 columns that each mean one thing (Qwen's yes-probability on fixed questions, written-form flags) against today's 64 dense numbers | `fact`, `ask-qwen`, `look-up`, `unknown` | a second trial, only if the feeds separate | class mean, nearest wording, k-means, Qwen alone |
- Said beforehand for all three: on the closed part she should only TIE the controls. A
  pass there shows the loop, not her. Her worth is read on the open part.
- She holds nothing over time: what was already tried, and the hop count, are carried by
  the harness as columns. The loop is the harness's; the choices in it are hers.
- The matron says yes as well as no; a label is the name of the act or destination,
  deposited with the row after her word. She is never told which expert was right.

## 4. "She decides, judges, and picks again" (a): Chloe's reading, for him to correct
- She picks (top class). The result is laid in her row. If that moment reads RESOLVED on a
  class named ANSWER / `give-it`, she stops. If it reads FRUSTRATED, or the matron says
  no, the pick failed and her SECOND class of the first reading is tried; an act already
  refused at this step is not repeated (the harness holds that).
- **OPEN, his:** who says "failed". Chloe's proposal: both are recorded; while she is
  taught only the matron's word moves a label (rule 18); her own FRUSTRATED reading only
  chooses what is tried next. In images there is no matron at the patch: a second look
  one pixel aside on a FRUSTRATED patch is the same idea, kept for a second stage.

## 5. Where it does not fit her (from the s078 probe and the drafts)
- A class is one centre and one width per column. A choice that hangs on how two columns
  go together is read at chance; the rows above were made so that it does not.
- The s052 record: tokens read 7–10 pp under the numbers they were cut from. Expect the
  ordinary conv net on pixels above her in the image trial.
- The logic task is a lookup on six columns; fetching, comparing and parsing sit in the
  harness. The language panel is written by hand and can leak the answer into the columns.
- The image decider and the experts are not grown by her (rule 12), and the decider is a
  conv net (against the s051 no-convolution principle, on his s078 words).

## 6. Rocky's answers (s079)
To the four questions put to him (the shared pieces first, jitter or core option; who says
"failed"; the order; whether the s078 study of the response rule and its check on the
day-70 bodies belong here): "1. Yes, jitter. 2. Her own frustration, 3. Okay. 4. This is a
new experiment have nothing to do with Vee or Xophia."
- 1: section 2 is built first; the reference column is 2.0 with a jitter, no core change.
- 2: **her own FRUSTRATED reading says "failed"** (this replaces Chloe's proposal in
  section 4: the matron's word does not decide it).
- 3: logic, then image, then language.
- 4: the s078 study of Vee's response rule is a separate matter and is not part of this.

## 7. The check of section 2, run and read (s079; toy leaves, synthetic rows, no labels given)
Built: `trioron/pcll/reading.py` (`read_moments`, `read_phasors`), its row in spec §9.15, its
test `tests/test_v2/test_reading.py` (5 pass), the check `experiments/progenitor/reading_check.py`.
Logs: `outputs/reading_check_s079.log` (8 columns, 16 true classes, 8,000 moments, seeds 0–3,
56 s) and `outputs/reading_check_f49_s079.log` (49 columns, 64 classes, 32,000 moments, seeds
0–1, 236 s). Noise SD .04. The k-means control has her class count, a k-means++ start, best
of five (the first run used one random start, which merged classes and made the control
weak; those numbers are not reported).

| row | 8 columns, reference ON | 8 columns, OFF | 49 columns, ON | 49 columns, OFF |
|---|---|---|---|---|
| (i) clean moments read RESOLVED | **.00** on all seeds | **.00** | .98, 1.00 | 1.00, .94 |
| clean gap: median; largest | 1.1; 2.0 | 1.9; 2.8 | 3.7; 4.4 | 5.6; 7.9 |
| named right: hers / k-means | 1.00, .86, 1.00, 1.00 / 1.00, .88, 1.00, 1.00 | 1.00 ×4 / 1.00, .94, 1.00, 1.00 | 1.00 / .97–.99 | .97–1.00 / .96–.97 |
| (ii) halfway moments read FRUSTRATED | 1.00 (but so does everything) | .16–.28 (the rest EMPTY) | 1.00 | .99–1.00 |
| top and second are the pair: hers / k-means | .35–.58 / .40–.58 | .41–.55 / .39–.60 | **.98, .99** / .94, .90 | .98, .91 / .90, .87 |
| clean against halfway, AUC: her gap / k-means ratio | .94–1.00 / .95–1.00 | .97–1.00 / .94–1.00 | .99–1.00 / .98 | .99–1.00 / .98 |
| (iii) noise reads EMPTY | **.14–.18** | .99 | **.00** | .93 |
| clean against noise, AUC: her margin / k-means distance | 1.00 / .99–1.00 | 1.00 / .99–1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| (iv) pair differing only in the largest column | 1.00 | 1.00 | 1.00 | 1.00 |
| (iv) pair differing only by scale | 1.00 | 1.00 | 1.00 | 1.00 |
| (iv) pair differing by one column, top against zero (the wrap) | **1.00** | **.50** (chance) | 1.00 | .50 |

**Read (Chloe's).**
1. **The reading works as a graded number at both widths; the STATE at K = 3 works only on a
   wide row.** For a moment sitting on its class, gap = √(Σ|T_top − T_2nd|² / 2). With 8
   columns that cannot reach 3 unless two classes are near-opposite on almost every column:
   every clean moment reads FRUSTRATED. With 49 columns clean moments resolve (.94–1.00) and
   halfway moments read FRUSTRATED with the right pair (.98–.99). Row (i) FAILS at 8 columns
   and passes at 49. This matters for his answer 2 ("her own frustration" says failed): on a
   narrow row she would call every pick failed.
2. **The reference column breaks EMPTY.** With it, noise reads FRUSTRATED, not EMPTY (.14–.18
   EMPTY at 8 columns, .00 at 49; without it .99 and .93). Reason, read from the numbers: the
   reference halves the circle, so every row leans the same way as every signature and the
   margin of noise rises (median 6.4 against 2.2 at 49 columns). The margin still separates
   noise from clean as a graded number (AUC 1.00). `unknown` is a taught class by his ruling
   (c), so EMPTY is not relied on; but it is lost with the reference and that is said here.
3. **Chloe was wrong about what the reference column is for.** Section 2 item (iv) said two
   classes differing only in the largest column would be at chance without it, and the image
   draft said a faint patch is stretched to full contrast. Both are false for her membership:
   the canonical frame gives every moment back its absolute values (`mixed.py:313-329`), and
   she tells such pairs apart with no reference (1.00). The stretch is true only of the
   lock-in deposit. The one thing the reference mends is the WRAP: a column near the top
   against the same column near zero is at chance without it (.50) and 1.00 with it.
4. On these closed synthetic rows she ties k-means at 8 columns and is a little ahead at 49
   (pair named .98–.99 against .90–.94; two seeds, synthetic, the control given her count).

**For Rocky, before the logic trial (32 narrow columns, most of them discrete lines):**
- (A) On a narrow row the state FRUSTRATED cannot say "failed". Native ways out, none built:
  several looks at the same thing added before the reading (evidence grows with looks, her
  own law; the helper's image draft proposed 8); or the gap read against the class's own
  spread instead of the noise band (a change of the test, rule 25). A fixed cut on the gap
  would work (AUC .94–1.00) but is a threshold, not her form.
- (B) The reference column: keep it for the image trial (pixels at the top of the range do
  occur) and accept no EMPTY there, or try the centred filter that `nest.py` already has
  (common-mode phasor subtracted, s039) for the margin. Not tried.

## 8. The reading on phasecytes that have lived (s079; read-only, nothing saved)
Rocky, to §7: "8 columns is too small to say anything isn't? Can you try with some of
trained phasecytes and can you check on what column size this pahsecytes was trained?" and,
to (B): "Keep the no Empty." (the reference column stays; EMPTY is given up).
The only lived phasecytes on disk are the incubator's bodies. Read here: the four throwaway
day-70 copies `outputs/incubator/copies/call_s{0..3}_court` (not an organism's home; loaded,
read, not written: file times unchanged). `experiments/progenitor/reading_bodies.py`, log
`outputs/reading_bodies_s079.log`. The last 2,000 moments each had lived, three leaves a body.

| leaf | columns it reads (continuous + discrete lines) | classes | clean ceiling √(2·columns) | RESOLVED, seeds 0–3 | gap: median; largest |
|---|---|---|---|---|---|
| ear (language) | 64 + 0 | 8–15 | 11.3 | .09, .61, .61, .59 | 2.7–4.4; 6.3–6.9 |
| soma (body sense) | 65 + 16 = 81 | 111–120 | 12.7 | **.00, .00, .00, .00** | .7–.9; 2.5–3.3 |
| kin (sense of change) | 16–17 + 13–22 = 30–38 | 12–15 | 7.7–8.7 | **.00** ×4 | .8–1.1; 2.6–2.8 |

No leaf reads EMPTY (the margin sits at its ceiling: these are her own moments).

**Read (Chloe's).** He is right that 8 columns alone say little, and §7's "needs a wide row"
was too simple. Width is not what decides. The soma is the widest leaf (81 columns) and
resolves nothing; the ear, narrower with few classes, resolves about .6 on three seeds.
gap = √(Σ|T_top − T_2nd|² / 2): it measures how far apart her two best classes are. A leaf
that has divided finely (111–120 classes) has a near neighbour for every class, differing on
a few columns, and the gap stays under 3 however many columns there are. The synthetic
49-column rows resolved because their classes were far apart on every column. So by this
state a lived, finely divided leaf is FRUSTRATED at every moment, and "her own frustration
says failed" (his answer 2) cannot be read from the state at K = 3 as it stands. Not known:
how a toy leaf on the logic or the patch rows divides, and so where it falls between the
ear and the soma.

## 9. The gap against the classes' own spread, and several looks (s079; built on his yes, run)
Rocky, to three ways out of §8: "1. yes. 2. Okay. 3. Not necessary, we just want to see if
this concept works. Comapred to k-means, I think it works." (1 = several looks added before
the reading; 2 = the gap read against the two classes' own spread, his yes under rule 25;
3 = a fixed cut, not taken.)

**Built** in `trioron/pcll/reading.py` (test: 7 pass):
- `band="spread"` (now the default; `"noise"` is the resolver's own and is kept). A
  signature's length is its tightness: a member's phasor scatters around T with
  E|Z − T|² = 1 − |T|². So gap = (E_top − E_2nd) / √(Σ|T_top − T_2nd|² · (1 − (|T_top|² +
  |T_2nd|²)/2) / 2): how many of their own spreads the moment sits from the boundary between
  her two best classes. No new number; K = 3 stays.
- Several looks: rows may be [N, V, columns]; evidence adds over looks, every band grows as √V.

**Synthetic check, reference column on (logs as §7, rerun):**
| | clean RESOLVED | halfway FRUSTRATED |
|---|---|---|
| 8 columns, noise band, 1 look | .00 ×4 | 1.00 |
| 8 columns, noise band, 4 looks | .04–.09 | 1.00 |
| 8 columns, **spread band, 1 look** | **.88–1.00** | **.88–.94** |
| 8 columns, spread band, 4 looks | .88–1.00 | .72–.85 |
| 49 columns, spread band, 1 look (two seeds) | .98, 1.00 | .96, .97 |

**The four lived day-70 copies (read-only, as §8), RESOLVED, noise band → spread band:**
ear .09/.61/.61/.59 → **.79/.84/.88/.83**; soma .00 ×4 → .08/.14/.13/.07; kin .00 ×4 →
.18/.13/.18/.17.

**Read (Chloe's).**
1. The spread band does what was asked: on the narrow synthetic rows clean moments now
   resolve and halfway moments read FRUSTRATED. Her own frustration can now say "failed".
2. Several looks do little here. Under the noise band four looks only double the gap (1.1
   to 2.2, still under 3). Under the spread band they are not needed for clean moments, and
   they make fewer halfway moments read FRUSTRATED (.72–.85), which is right in itself: more
   looks tell her which side a thing leans. Looks stay in the code; no trial depends on them.
3. The soma and kin of the lived bodies stay mostly FRUSTRATED even by their own spread
   (.07–.18). Their 111–120 classes overlap by their own measure. That is a finding about
   those bodies' classes, not about the reading; this experiment does not use them.
4. On "compared to k-means it works": as a concept, yes, the pieces behave. As a result she
   TIES k-means on these closed synthetic rows (§7). Nothing here shows her ahead; that is
   what the open part of each trial is for.

## 10. The logic trial, run and read (s079; toy leaves; the gate is NOT passed)
Rocky, to the draft's defaults (chained programs on a ring of 5; four table experts, FETCH,
ANSWER; label = the act that was right; UNKNOWN taught on operation 5, which has no expert;
the matron at every step; a free toy layout; gate: not under the plain controls by more
than .05 on routing, and UNKNOWN said on operation 5, four seeds): "Yes, go ahead."
`experiments/progenitor/router_logic.py`, log `outputs/router_logic_s079.log`, 464 s.
- Row: 21 statement columns (value held 5, operation waiting 6, ended, her last act 8,
  refused); all become discrete lines, so no reference column is needed.
- Life: 600 one-operation programs in four waves, 600 mixed (operations 1–5, 2–4 long);
  then the OPEN PART: 300 programs that also hold operation 6, whose expert arrives with it.
- Changed from the draft, said here: k-means was not run (nearest mean and least squares
  were); the fifth operation is TAUGHT as UNKNOWN (his ruling c), so the never-seen thing
  is operation 6; at the test she acts on her first pick and nobody corrects her.

Unseen programs, steps right / whole chains right, seeds 0–3:

| | her | nearest mean | least squares (refitted every sitting) |
|---|---|---|---|
| after phase 1, operations 1–4 | .95/.71, .78/.17, .82/.26, .93/.61 | .78/.16, .80/.17, .78/.14, .90/.44 | 1.00/1.00 ×4 |
| after phase 1, operation 5 (UNKNOWN) | .95/.72, .78/.22, .83/.32, .89/.45 | .72–.78 / .00 | 1.00/1.00 ×4 |
| after operation 6 arrived: old operations | .99/.91, .88/.41, .91/.51, .97/.81 | as before | 1.00/1.00 ×4 |
| after operation 6 arrived: operation 6 | .84/.19, .75/.12, .84/.20, .86/.27 | .71–.79 / .00 | 1.00/1.00 ×4 |
| first wave, read again at the end | 1.00/1.00 ×4 | 1.00/1.00 | 1.00/1.00 |
| her classes (named) | 115 (112), 103 (92), 109 (102), 108 (104) | | |

- **The gate is not passed.** Least squares is right at every step on every seed, on the
  old operations and on operation 6 after 300 programs. She is .05–.22 under it on steps
  and far under it on whole chains (.17–.71 against 1.00); on operation 6 she gets .12–.27
  of chains.
- She is above the nearest mean on whole chains on every seed, and she does learn UNKNOWN
  for operation 5 (as a taught act, to the level of her other acts). Her early memory holds
  (first wave 1.00). More life helps her: the old operations rose from .78–.95 to .88–.99
  of steps over the 300 late programs.
- Operation 6 before anyone taught it: her first pick was E2, E2, UNKNOWN, UNKNOWN; none of
  her first 20 picks there was right (a new act cannot be picked before it has a name).
- **Her own frustration said almost nothing here.** On the old operations she read
  FRUSTRATED at .00 of moments while being wrong at .05–.22 of them: her classes on
  discrete lines have no spread, so any lead reads as clear. Only on operation 6 did it
  speak: FRUSTRATED at .06–.14 of moments, wrong at .44–.75 of those against .06–.23 of the
  rest.

**Read (Chloe's).** The draft named this beforehand ("where this does not fit her"): the
act hangs on 7 of the 21 columns, but all 21 vote. Value held and last act vary inside one
act, so she cuts each act into about 110 classes, one per combination met, and each needs
three named members; a combination not yet met falls to a neighbour with another act's
name. Least squares simply gives the other 14 columns no weight. That is the difference,
and it is her form (every column votes), not a lack of teaching time alone. Not tried,
and not tuned after the fact: a row of only the 7 columns that matter (it would say the
loop works when the row is chosen for her, which is the harness doing the reasoning).

## 11. The image trial, run and read (s079; toy leaves; G1 passed, G2 and G3 NOT passed)
Rocky to the draft's six open decisions (`router_drafts/image_s078.md` section 6): "Yes to
all, go ahead." `experiments/progenitor/router_image.py`, Fashion-MNIST, four seeds,
11,400 s (the draft guessed under one hour; her life alone is 14–18 minutes per leaf, and
there are two leaves per seed). Log `outputs/router_image_s079.log`.

**Part A, test accuracy (10,000 images), seeds 0–3 and mean:**

| arm | 0 | 1 | 2 | 3 | mean |
|---|---|---|---|---|---|
| 1 hers, class only | .798 | .801 | .803 | .808 | .803 |
| 2 hers, class + top-two | .802 | .812 | .810 | .807 | .808 |
| 3 k-means, index | .799 | .792 | .807 | .806 | .801 |
| 4 k-means, two nearest blended | .822 | .810 | .822 | .820 | .819 |
| 5 random patches as codebook | .792 | .788 | .800 | .794 | .794 |
| 6 pixels, learned 7x7 layer | .820 | .800 | .815 | .821 | .814 |
| 7 hers, bag of tokens | .718 | .716 | .720 | .718 | .718 |

- **G1 PASS:** her tokens are level with k-means' on every seed (−.004 to +.009).
- **G2 NOT PASSED:** the top-two reading adds +.004, +.011, +.007, −.002; seed 3 is under.
  The same help given to k-means (arm 4) adds +.014 to +.023 on every seed.
- She ran to the ceiling of 256 classes within the first quarter of her life on every seed
  and stayed there. Division did not stop by itself on real patches.
- Test patches by state: RESOLVED .35, FRUSTRATED .65, EMPTY .00 (with ink: .27–.29 / .71–.73).
- Token changes when the image moves one pixel: hers .53, k-means .55. Half of all tokens
  change either way; the still-eye caution of s051 holds for both.
- Random patches as a codebook lose only .01; the grid matters (bag −.085).
- Arm 6 was guessed at .88–.90 and read .80–.82: this small net at 15 epochs is the
  ceiling here, and her tokens sit .01 under it, not 7–10 pp as the s052 record priced.

**Part B (bag and trouser withheld, then 1,000 images of all ten):**
- **No class was born** on any seed: she was at the ceiling before the new garments came.
  The open part was therefore not tested as meant. The smoke had shown this; it was run as
  signed.
- Old tokens held: hers .78, .73, .74, .79; k-means refitted .67, .68, .70, .72 (hers
  above on every seed). But with no class born, a quarter of her old tokens changed from
  living 1,000 more images alone: her signatures move.
- Inked patches of the new garments: FRUSTRATED .73–.76 before, .72–.74 after; the old
  garments read the same (.70–.73). Her reading does not mark the unknown garments.
- Decider, new two garments, after new rows + last layer on 500 labelled images: hers
  .60, .71, .63, .49; k-means kept (last layer only) .76, .63, .70, .55. Hers above on
  one seed of four. Old eight: hers .70–.74, k-means kept .71–.74. k-means refitted with
  the decider trained in full: .76–.78 / .93–.96.
- **G3 NOT PASSED** (first half holds on every seed, second half on one).

**Chloe's reading.** As a tokenizer of patches she is a codebook as good as k-means and no
better; the draft had said a class of hers is one centre per pixel, as k-means' is. The
top-two reading helps a little and less than the same blend helps k-means: on real patches
two thirds of her moments read FRUSTRATED, so her blend weight sits near one half for most
patches and carries little; k-means' distance ratio is a finer number. What she was to add,
growing without a refit, could not show at this ceiling. Not tried, and not tuned after the
fact: a higher or no ceiling (then part B could be read, but she may divide without end on
patches); a stop to her division on patches is not designed.

**Part B again at a ceiling of 1,024, one seed (Rocky: "Okay lets try 1."; log
`outputs/router_image_cap1024_s079.log`, 6,935 s).** She reached 1,024 classes before the
middle of her life (754 at the first quarter) and stayed there; again no class was born
when bag and trouser came. Old tokens held .769 (refitted k-means .667); new two garments
.629 against k-means kept .640; old eight .733 against .740. G3 not passed. So the
ceiling was not what hid her growth: on real patches she divides until whatever ceiling
she is given, and is full before anything new arrives. The open part cannot be read on
patches until her division stops by itself there; that is not designed.
