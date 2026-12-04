> DRAFT by Chloe, s079 (2026-12-04), rewritten to Rocky's patch-scanner idea (s078, end of session).
> It replaces the helper's s078 draft (a conv net first, she routes after; kept in git at `88d43d5`).
> NOT signed by Rocky, nothing built, nothing run. Toy leaves only; no organism is touched.

# DRAFT (design only): images — she scans patches and names each, a small conv net decides

Marking: **[code file:line]** = read in the code; **[record]** = an earlier result on file;
**[reasoned]** = follows from code read, not run; **[guess]** = neither.

## 0. Rocky's idea, in his words, and what is settled
"in conv layer, you have a moving frames as an input ... We just turn the moving frames into a
classified discreet signals instead and put that into a smaller convolution layer. For example
instead of giving a reading of 9x9 area, it gave 'curve' as an input or 'star' ... We will have
massive trained nerve at the beginning but smaller conv layer for decision."
Settled by him (s078): the scanner is a **phasecyte leaf**; the classes are **her own** (found by
her, not named); her output per patch is **the class plus the top-two reading**; the top-two
reading may be built, as a readout. Here she is a sense (a tokenizer), not a router.

## 1. What exists and can be reused
- `PhasecyteLeaf(sense, genesis_pool, seed, group, window, class_cap, manifold, composer)`:
  germline, genesis and the mixed-stream controller in one call; `observe(x, labels)` is one
  sitting [code trioron/pcll/nest.py:40-68]. Labels may be all `None`.
- Read without learning: `pockets_of(x)` deposits nothing; `classify(x)` gives the best class
  and its margin; `templates()` gives every class's signature [code mixed.py:1632-1666].
- Only the best class is kept per moment [code mixed.py:545-575]. The second class and the gap
  are not there: this is the top-two reading to build (section 2.3).
- Division finds classes with no label: least-coherent column, two means on the circle, both
  children at least 25 members and above the noise-slicing floor [code division.py:33-37].
  Hard ceiling of 128 live classes by default, a parameter of the leaf [code division.py CLASS_CAP].
- Lineage of a division is kept (parent to children) [code mixed.py:255-258; spec 10.7].
- Fashion-MNIST and MNIST are on disk (`outputs/data/FashionMNIST/raw`, `MNIST/raw`).

**Earlier records that bear on this (to be read before believing a result):**
- s052, a k-means codebook of windows on CIFAR-100, 25 classes [record
  docs/design/canonical_frame_primitives.md 2c]: every read of tokens was UNDER the read of the
  numbers they were made from; "quantisation itself costs 7-10 pp", whatever the codebook size.
  The same sign is to be expected here. The top-two reading is the part of his design that
  gives some of that back; whether it does is gate G2.
- s051 [record spec 10.11]: a phasecyte reading whole images caps at .05 on CIFAR-100
  (template impurity), and "templates need a still eye" (a jitter of 1 pixel abolished class
  discovery). Here a class is of a 7x7 patch, not of an image, and the eye is moved by a fixed
  step; a shape that falls between two steps is still another class.
- The locally-connected and conv-by-emergence nulls do not apply: one scanner is used at
  every place (his answer to Chloe's objection, s078).

## 2. The design

### 2.1 The scan
- Image 28x28, values 0..1. Patch 7x7, step 3: places 0, 3, ..., 21 on each axis, so 8x8 = 64
  overlapping patches per image, read row by row ("sequentially moving to scan").
- One moment of hers = one patch = 49 pixel columns + 1 reference column = 50 columns.

### 2.2 The frame (decision d, value NOT yet confirmed)
- CORRECTED after the s079 check (`docs/design/phasecyte_router.md` section 7): her quantizer
  stretches each moment's own range [code trioron/core/receptor.py:32-39], but her membership
  reads the canonical frame, which gives the absolute values back; a faint patch is NOT
  stretched there. What the reference mends is the wrap only: without it full ink sits beside
  no ink on the circle (a pair differing so is at chance, .50; with the reference 1.00).
  Its cost, measured: noise no longer reads EMPTY (.00 at 49 columns; .93 without it).
- Reference column = 2.0 in every moment (twice the largest pixel). Then pixel p falls in
  pocket 500 x p in every moment: no ink at angle 0, full ink at the opposite side of the
  circle, the same for every patch [reasoned].
- Two facts from the code decide how it is fed:
  - a column with one value is starved at genesis and one with 8 or fewer values becomes a
    discrete line; neither sets the frame [code progenitor.py:236-250, core/scheduler.py:264-289].
    So the reference needs a tiny jitter (2.0 +- .001) to count as continuous. This is a
    workaround; the clean form is a fixed-frame option in the core (rule 25, his word).
  - membership reads the canonical pockets clamped to 1..999 [code mixed.py:328, 365], so "no
    ink" is a phasor at angle 0 and counts in her choice of class, though it deposits nothing
    in the period's lock-in [code lockin.py:63-66]. A wholly blank patch is then a class of
    hers like any other, not EMPTY [reasoned, not run].
- Cost of the reference: half the circle is spent, and EMPTY is lost (above).

### 2.3 Her output per patch: class plus top-two reading (a readout; decision b = yes)
For one moment with phasors Z and class signatures T [C, 50]:
- evidence E_k = sum over columns of Re(Z x conj T_k); margin m_k = E_k / sqrt(sum |T_k|^2 / 2);
- top = her class as `classify` gives it (the same ranking rule she uses for membership at
  that time, raw E while growing, E/sigma once settled [code mixed.py:565-570]); second = next;
- gap = sum Re(Z x conj(T_top - T_2nd)) / sqrt(sum |T_top - T_2nd|^2 / 2): the resolver's own
  test for one moment [code resolve.py:95-104];
- state: EMPTY if m_top < 3; FRUSTRATED if gap <= 3; else RESOLVED (the resolver's K = 3).
- Returned: (top, second, m_top, gap, state). No deposit, no growth, no status is changed.
- Measured in the s079 check at 49 columns + reference, synthetic classes: clean moments read
  RESOLVED .98-1.00, halfway moments FRUSTRATED 1.00 with the right pair .98-.99. At 8 columns
  no clean moment resolves. Real patch classes lie closer together than the synthetic ones:
  the share RESOLVED on patches is not known.
- Where it lives: a new file `trioron/pcll/reading.py` (one concept; `mixed.py` is already
  1,666 lines), with a row in the spec's partition (section 9) BEFORE the code, and a test.

### 2.4 The decider (a small conv net behind her)
- Input: the 8x8 grid of her readings. Two arms of the same net:
  - **class only:** each cell is the embedding of `top` (a table of C x 8 numbers);
  - **class + top-two:** each cell is w x emb(top) + (1 - w) x emb(second), with
    w = .5 + gap/6 held in .5..1 (equal blend at no gap, pure top at gap >= 3), plus one
    channel m_top / 10. No free number beyond her own K.
- Net: conv 3x3 x 16, pool, conv 3x3 x 32, global pool, linear to 10. About 7 K numbers with
  the table. Trained by gradient on labelled images, in ordinary batches: it is a plain net
  and an expert outside her, not an organism (rule 10 is about her).
- "Massive nerve first, small decider after": her side is 50 columns x up to 256 classes of
  signatures and their buffers; the decider is 7 K numbers.

### 2.5 Her life in the trial
- She lives a stream of patches with NO labels: images in a fixed order per seed, each
  scanned row by row; a sitting every 1,000 patches (about 16 images). Never batch-trained.
- While the decider is trained she is read with `pockets_of` (no deposit). She is not frozen;
  she is simply not living then. In part B she lives again.
- No matron speaks to her in this trial. Said plainly: this is not matron-style teaching of
  her; labels reach only the decider. How a correction on an image could reach her patch
  classes is not designed (section 5).

## 3. The smallest first trial

**Data, per seed (0-3):** Fashion-MNIST. 3,000 training images are her stream (192,000 patches,
192 sittings); 20,000 other training images train the decider; the 10,000 test images are
read once at the end.

**Her:** one `PhasecyteLeaf`, 50 columns, `class_cap` 256 (headroom for part B; her live count
is reported, and whether she stopped by herself or at the cap), composer off, manifold on.

**Part A, closed set (10 classes).** Arms, all with the same decider, budget and images:
1. hers, class only;
2. hers, class + top-two;
3. k-means codebook on the same 49 pixel values, k = her live class count, fitted on her
   3,000 images; bare index;
4. the same k-means with its two nearest centres blended by their distances (the control is
   given the same help as arm 2);
5. a codebook of k random patches (does finding the classes matter at all);
6. no codebook: the same net on pixels through a learned 7x7 step-3 first layer (the ordinary
   small conv net);
7. her tokens as a bag (counts per class, a linear layer): does the grid matter.

Said beforehand: arm 6 will be highest [guess: .88-.90]; arms 1-4 under it, by the s052
record. On a closed set she should only TIE arm 3. A pass in part A shows the pipe works,
not that she is worth having.

**Read, per seed and mean:** test accuracy per arm; her class count; share of patches
RESOLVED / FRUSTRATED / EMPTY; share of patches whose token changes when the image is moved 1
pixel (hers against k-means: the shift caution, measured); wall-clock of her life.

**Part B, the open part (where she may earn her keep).** The same trial with two classes
(bag, trouser) taken out of her stream and the decider's images. Then 1,000 images holding
all ten classes go through her and she lives them (192 -> 256 sittings). Read:
- classes born after the new garments arrive; the new garments' patches by state before and
  after (do they read FRUSTRATED or EMPTY before she has grown for them);
- **old tokens held:** share of old-class test patches whose token is the same, or a child
  of the same, after her growth;
- the decider with a child's embedding copied from its parent and ONLY the new rows and the
  last layer trained on 500 labelled images of all ten: accuracy on the old eight and the new two.
- Controls on the same numbers: k-means kept as it was (cannot grow); k-means refitted on
  everything (every token changes; decider trained again in full: the ceiling for a codebook).

**Cost [guess]:** her life 192,000 moments x 50 columns: s049 lived 90,000 moments in about
2 minutes, so minutes per seed; reading 30,000 images x 64 patches in chunks, minutes; seven
small nets, minutes. Under 1 hour and under 2 GB for four seeds. One seed is run and timed first.

## 4. Gates proposed (the bars are Rocky's; fixed before anything runs)
- G1 (the pipe): arm 1 is not under arm 3 by more than .02, on all four seeds.
- G2 (his top-two reading pays): arm 2 above arm 1 on all four seeds.
- G3 (growth): in part B, old tokens held above the refitted k-means, and the new two
  classes above the k-means kept as it was, on all four seeds.
- Reported beside, not gated: arm 6 (expected above everything), arm 5, arm 7, the shift share.

## 5. Where it does not fit her, and what is not known
- A class of hers is one centre and one width per pixel, the pixels independent (handoff
  s078 section 2). For patches that is what k-means holds too; nothing she does here is
  beyond a codebook except growing it mid-stream without refitting.
- A bare class throws away how the patch fitted; the s052 record prices that at 7-10 pp. The
  top-two reading gives back two classes and one number, not the patch.
- Step 3 leaves a shape up to 1 pixel off its nearest patch; a class per offset is likely.
  Not measured until the shift share is read.
- Not known: whether the jittered reference behaves as reasoned; how many patch classes she
  grows and whether division stops by itself on real patches or runs to the cap; whether a stream in scan order (64 patches of one garment in a row) harms
  division against a shuffled one; whether the blank class swallows faint patches.
- Not designed: any path from the matron's word on an image back to her patch classes.
  His answer (a), "she picks, judges, and picks again", has a native form here that is NOT in
  this trial: a patch that reads FRUSTRATED is looked at again one pixel aside, and the look
  that resolves is kept. Her own reading says "failed"; the cost is up to 9 looks per patch.

## 6. Rocky's decisions
1. The reference column: 2.0 with a tiny jitter (no core change), or a fixed-frame option in
   the core first (rule 25)?
2. Patch 7x7, step 3 (64 per image). Or without overlap (16 per image)?
3. The decider is a plain conv net trained by gradient in batches. The s051 no-convolution
   principle (`docs/design/retina_phasecyte.md` 1.1) is set aside for it, on his s078 words. Yes?
4. Codebook ceiling 256, her stream 3,000 images.
5. Part B in the first trial (Chloe's proposal: yes, it is the only part that tests her), or after.
6. The gates of section 4.
7. The second look on a FRUSTRATED patch: a second stage, or never.
8. The top-two reading as its own file `trioron/pcll/reading.py`.
