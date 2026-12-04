> DRAFT by a helper, s078 (2026-12-04), for Chloe to combine. NOT signed by Rocky, nothing built, nothing run.
> Combined reading and the decisions: docs/handoff/HANDOFF.md (s078) section 4.

# DRAFT (design only, nothing built or run): images — a conv net looks, she routes, a specialist answers, she reads again

Marking: **[code file:line]** = read in the code this session; **[guess]** = not read or not run.
Paths relative to `/home/marcrockhat/trioron-project`.

## 1. What exists and can be reused

**Her side**
- `PhasecyteLeaf(sense, genesis_pool, seed, group, window=1000, class_cap=43, manifold, composer, input_shape=None)`:
  builds germline + genesis + `MixedStreamController` in one call; `observe(x_sensed, labels)` = deposit + boundary
  [code trioron/pcll/nest.py:40-68]. `sense` is any callable, so a frozen conv net + scaling can be the sense. [guess: not run]
- Labels at deposit time, sparse, per row [code mixed.py:262-297]; labelled rows move to the class whose trusted
  majority matches [code mixed.py:681-729]; majority needs 3 tags and .6 share [code labels.py:224-227, mixed.py:659-679].
  `names()` parses labels as `"c<int>"` [code nest.py:79].
- Read without learning: `classify(x, k_reject)` -> (class, margin), -1 = "nothing I know"; `pockets_of` deposits nothing
  [code mixed.py:1636-1666]. So she can answer first and be taught after.
- The three states exist only PER PERIOD: `Resolver.resolve` on a lock-in view [code resolve.py:81-105]; the mixed
  controller's status is EMPTY / FRUSTRATED-if-a-division-is-proposed / RESOLVED per window [code mixed.py:336, 431-432].
  Per moment only the best class and its margin are kept [code mixed.py:565-574]. A per-moment second-best is NOT built.
  `Resolver.resolve` accepts "anything with .re/.im/.n" [code resolve.py:82], and `_evidence` is static and already
  called from outside [code nest.py:104-112], so a per-image reading can be made outside the core. [guess: not run]
- Router over leaves + dream into gradient leaves: `PhasecyteNest`, `dream_distill` [code nest.py:116-226];
  bench `experiments/progenitor/hybrid_nest.py:53-126`. Its router is a fitted QDA, not her.
- Earlier image work: `experiments/progenitor/cifar_eye_nest.py:1-63` (retina eye, CIFAR-100, 20 tasks);
  spec 10.11: phasecyte-first on CIFAR-100 "caps at ~0.05 full (template impurity)" [paper/v3/spec.md:4167-4168].
  Gradient conv in trioron cells: `conv_depth_shifted_mnist.py:1-60`; fixed Gabor conv: `mnist_conv_fixed.py:1-20`.
  Frozen MobileNetV3-Small sense: `trioron/legacy/senses/cortex.py:1-40` (576 -> 64 random projection: a dense code,
  the form she reads worst). CIFAR taxonomy: `archive/experiments/cifar/bench_taxonomy_l1.py:1-20` (classical senses).

**On disk (listed only, nothing loaded)**
- `outputs/data/MNIST/raw`, `FashionMNIST/raw` (full idx files); `EMNIST` 2.2 GB; `cifar-100-python/{train,test,meta}`;
  `KMNIST/raw` is empty (8 KB). `cifar-10-python.tar.gz` is 15 MB (the real archive is ~163 MB): treat as broken. [guess]
- `outputs/data/cifar/feat_*.pt` (pre-computed CIFAR features, named in `experiments/progenitor/cifar_continual.py`; not opened).
- `~/.cache/torch/hub/checkpoints/mobilenet_v3_small-047dcff4.pth` (the only pretrained net found).
- `outputs/blindman_v3_donors/v3_seed42_macro*.pt` (CIFAR macro experts; not opened). torch 2.11 / torchvision 0.26, 6 threads, ~5.9 GB free.

## 2. The design

**The first net G (the eye).** A small plain conv net (torch, not trioron cells): conv 3x3 x8, pool, conv 3x3 x16, pool,
linear to C classes; about 5-9K parameters, deliberately weak so it has real confusions. Trained with gradient on a
pre-training split she never sees, then frozen. One temperature T is fitted on a small calibration split and frozen.

**What she reads: C class scores + one "who spoke" column + one pilot column.**
- Scores `s_j = softmax(z/T)_j` in 0..1. Each column means one thing alone (her good form, handoff section 2).
- Problem 1, found in the code: the quantizer stretches each moment's own min..max over the 1000 pockets
  [code trioron/core/receptor.py:32-39]. With bare scores the winning class is always pocket 1000 and deposits
  nothing in the lock-in, and scores near 0 are pocket 0 and deposit nothing [code lockin.py:68-72, spec 10.3].
- Problem 2: the circle wraps. In her canonical frame [code mixed.py:313-329] a score of .97 (pocket 970) and a score
  of .01 (pocket 10) are 14 degrees apart: a confident winner looks like a loser. [arithmetic, not run]
- Proposed fix without touching the core: a **pilot column** held near 2.0 in every moment. It takes pocket 1000
  (the "gain reference" of spec 10.3), the scores then fall in pockets 0..500, so "no" and "yes" are opposite
  phasors (the best separation the circle has). The pilot must carry more than 8 distinct values (tiny jitter) or
  genesis starves it or makes it a labelled line, and labelled lines do not set the frame
  [code progenitor.py:236-250, core/scheduler.py:283-289]; it must be present from the first window because the frame
  freezes at her genesis [code mixed.py:294-296, 367-368]. This is a workaround; a fixed-frame option in the core is
  the clean form and is Rocky's decision. Half the pockets are spent on purpose.
- "Who spoke": 0 = G, 1..K = specialist k. At most 8 values, so genesis makes it a labelled line
  [code progenitor.py:245-250, receptor.py:19-26]. She has nothing for time (handoff section 2), so the harness must
  carry the hop in a column; she does not remember that an image was already sent.

**Specialists.** Each specialist S_k is a small conv net (10-15K parameters) for one confusion group (a few classes
plus one output "not mine"), trained with gradient on the pre-training split, frozen. Trial 1: groups fixed beforehand
from G's confusions on the calibration split. Later stage: a group is whatever one of HER mixed classes holds.

**How her classes map to specialists (through labels, not by hand).** Her classes are signatures over the score row.
Each class is named by the tags of its current members [code nest.py:82-97]:
- trusted majority name (>= .6) -> the class means "accept, answer that name";
- no trusted majority, tags shared by names a, b -> the class means "send to the specialist owning a and b".
So a class of hers is a recurring pattern of G's doubt ("shirt .5, coat .3"), and its tag mix says who must look.

**What comes back.** The specialist's scores are folded into the SAME row form: the mass G gave to the group is
re-divided inside the group by the specialist; its "not mine" share goes back to G's other classes; "who spoke" = k.
She reads that row as a new moment and routes it again by the same rule.

**Using the three states, per image.** One image = one short period of V looks (V = 8 small shifts of the image
through the frozen net), deposited and read with the resolver's own two tests [code resolve.py:81-105]:
- RESOLVED on a named class -> accept. RESOLVED on a mixed class -> send to its specialist.
- FRUSTRATED (top two classes inside the gap band) -> send to the specialist owning both names; if none owns both,
  to the two owners, and both returns are read.
- EMPTY -> "I do not know"; nothing is sent.
Why V looks and not one: with one moment and two classes differing on d opposite columns the gap margin is sqrt(2d)
[from resolve.py:99-104, arithmetic], so on score rows (d about 2) a single look can never clear the gap of 3 and
every image would read FRUSTRATED. Evidence that adds over repeated looks is her own law. Risk: s051 found "templates
need a still eye" on pixels [spec.md:4167]; whether shifted looks blur score-row signatures is not known.
**Stop:** accept on RESOLVED-named; at most 2 hops; after the cap answer the leading name and count it "unsure".

## 3. Teaching as a stream (matron style)

- One moment = one image -> frozen G (or a returned specialist row) -> one row of C + 2 columns. Images arrive one
  at a time in a fixed order per seed; a boundary (her sleep) every 500 moments. She is never batch-trained; the conv
  nets are organs outside her, trained before her birth, frozen.
- Order of a moment: she answers first with the read-only path (`classify` / the per-image resolver, no deposit);
  then the matron replies; then the rows of that image (G's row and any returned rows) are deposited with or without
  the label. This order is supported by the code [mixed.py:1651-1655 then 262-297].
- The matron's reply becomes the label `"c<true class>"` on those rows. **Correction alone is not enough:** if only
  her errors are labelled, a class's tags are made of its mistakes only and its name flips to the wrong one
  [follows from mixed.py:659-679; guess, not run]. So the matron also says "yes" (label = her right answer).
  Stage a: every moment answered; stage b: thinned (the s034 record: 5% labels stayed at baseline,
  mixed.py:603-610, so thinning is a measured risk).
- Unsupervised: her divisions, her class count, which patterns of doubt become classes, the settling of each division
  on later deposits. Labels never create a class [code mixed.py:683-687].
- "I do not know" (rule 20: a learned reply, not a threshold): foreign images (MNIST digits shown to a Fashion
  organism) are answered by the matron with the label `"c<unknown>"`; EMPTY by the floor is read beside it, separately.
- Toy leaves only. No living organism is touched.

## 4. Smallest first trial

- **Data:** Fashion-MNIST (on disk). 60K train split per seed: 20K pre-training (conv nets only), 2K calibration,
  30K her stream, 8K spare; 10K test read frozen. Foreign set: 2K MNIST digits.
- **Nets:** G about 6K parameters [guess: ~.85 alone]; 2 specialists of about 14K (tops: T-shirt, pullover, dress,
  coat, shirt; footwear: sandal, sneaker, boot), each with "not mine". Total about 34K.
- **Her:** one `PhasecyteLeaf`, 12 columns (10 scores, who spoke, pilot), composer off in arm 1 and on in arm 2
  (pair cells are the only thing she has for columns that go together), class_cap 128, window 500, V = 8.
- **Controls on the same numbers** (same frozen nets, same rows, same labels, same loop where a router is needed):
  1. G alone (argmax of its scores).
  2. One conv net of the same total parameters (about 34K), trained on the same 20K.
  3. k-means router on the same score rows, k = her live class count, clusters named by the same labels.
  4. Random router sending the same share of images to specialists.
  5. The ordinary cascade: send when top1 - top2 of the scores is under a cut chosen on the calibration split.
     This is the honest rival; I expect it to be hard to beat on a closed set of classes. [guess]
  6. Oracle router (ceiling: send exactly when G is wrong and a specialist owns the truth).
- **Read (frozen test, per seed and mean of seeds 0-3):** final accuracy of each arm; share sent; of those sent, share
  that needed it and share that were mended; "I do not know" on Fashion against on MNIST digits; her class count and
  wall-clock; accuracy on the first 5K of the stream re-read at the end (rule 22, early memories).
- **Part B, same nets, the only place she may earn her keep:** G and the specialists are trained WITHOUT two classes
  (bag, trouser). They enter the stream at moment 15K. Read: do their rows go EMPTY or divide off; after the matron
  names them and a third specialist is attached to that class, are they answered, with nothing lost on the old eight.
  Controls 3 and 5 on the same rows (5 cannot name an unseen class; 3, refitted online, can).
- **Cost [guess]:** conv training 4 nets x 4 seeds, a few minutes in all; her stream 30K rows x 12 columns, 60 sleeps,
  minutes per seed; under 1 hour and under 1.5 GB for everything. Run one seed first and time it.

## 5. Not known, risks, and Rocky's decisions

**Where the design does not fit her (plainly)**
- On class scores the routing rule is nearly trivial: argmax and the top-two gap already hold it. She adds at most
  named patterns of doubt, "I do not know", and growth without forgetting. On a closed class set she may only tie control 5.
- Scores sit at the two ends (0 and 1), exactly where bare receptors deposit nothing and the circle wraps; the pilot is a patch.
- A single look carries too little evidence for a parameter-free FRUSTRATED; V looks are needed, or a tuned threshold
  (which is a parameter, against her law).
- She cannot hold "this image was already sent"; the harness carries it. The loop is the harness's, the decisions hers.
- Softmax columns sum to 1, so they are not independent; not measured whether that harms her.
- The specialists are not grown by her (matron rule 12: "she grows her own organs") and conv is against the s051
  no-convolution principle (docs/design/retina_phasecyte.md:42-56) and the pure-trioron scope note.

**Not known**
- Whether the pilot column behaves as reasoned (frame, starve rule, lock-in mask): read from code, not run.
- Whether shifted looks keep signatures tight; whether 12 columns give division enough to work with (ceiling
  margin sqrt(2W) = 4.9 against a floor of .6 of it, mixed.py:576-601).
- Whether "yes" labels on every moment make her a plain nearest-class-mean (then control 3 equals her).
- Whether the per-image resolver can be driven from outside without a core change.

**Rocky's decisions**
1. Is a frozen gradient conv net allowed as her eye and as specialists (s051 principle, pure-trioron scope)?
2. Pilot column (no core change) or a fixed-frame receptor option in the core (spec change first)?
3. One image = V looks (a short period), or a single look with a set threshold?
4. The matron says "yes" as well as correcting? At what rate, and does thinning belong to the first trial?
5. "I do not know": learned from the matron's label, the floor, or both read side by side?
6. Fashion-MNIST for trial 1, or straight to CIFAR-100 superclasses (heavier; the 0.05 record is there)?
7. Is Part B (new classes mid-stream, a specialist attached to one of her classes) in the first trial or a second stage?
8. The gates: which reading must beat which control, fixed before anything runs.
