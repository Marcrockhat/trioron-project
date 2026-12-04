> DRAFT by a helper, s078 (2026-12-04), for Chloe to combine. NOT signed by Rocky, nothing built, nothing run.
> Combined reading and the decisions: docs/handoff/HANDOFF.md (s078) section 4.

# DRAFT — language for the phasecyte: a feed she can route, and the answer read back
Chloe's helper, s078. Design only; nothing built, nothing run, no organism or copy opened. Toy leaves only (rule 24).
Every claim about code is marked **[code file:line]** (read) or **[guess]**. Numbers from plan sections are marked [plan §].

## 1. What exists and can be reused
- **Qwen, called today**: `experiments/incubator/reflex.py`. `Reflex.read(text)` gives the hidden state without answering, the prompt head kept decoded so each call decodes only the text and tail [code reflex.py:64-87]. `Reflex.answer(prompt)` is greedy and returns the text, per-token log-probs and two hidden states [code reflex.py:89-109]. `_logp()` gives the full next-token log-probabilities [code reflex.py:56-58] — this is all a yes/no column needs. Measured s064: loads in 3 s, ~1.8 GB, ~21 tok/s [docs/design/incubator_matron.md:59]; a read ~0.5 s [same, :435].
- **Wikipedia**: `experiments/incubator/wiki.py` — `Wiki.search(query, n)`, `by_path`, `paragraphs(entry)` [code wiki.py:45-49, 27-39]; `console.keywords()` strips a question to content words [code console.py:49-52]. `llama_cpp` 0.3.23 and `libzim` both import here (checked).
- **Today's feed**: `HiddenStateSense` = z-score, PCA to k, whiten [code trioron/senses/hidden_state.py:21-37]; `language_sense()` fits it once on wiki sentences + stage-2 questions [code vee_body.py:33-42]; 64 columns at 0-64 of 148 [code trioron/organs/layout.py:17-20].
- **The exchange as built**: she replies first from the label her class holds, then the matron's right reply is a label on that moment [code birth.py:74-78, plan §16.2]; hunger / Numa / Mima and "open a new thing only when nothing is hungry" [code birth.py:81-112]; `talk` already puts what she does not know to Qwen and the library, shown BESIDE her, never heard by her [code birth.py:232-258].
- **Material**: `outputs/incubator/self_wordings_rich.jsonl` — 317 taught, 36 held (6 a fact), 35 near, 35 other (counted); cached read states `self_keys_rich.pt`, loaded by `birth.material()` [code birth.py:52-71]. 40 Wikipedia facts in waves: `pilot_stream.py` [code :1-30]. Ambient: `wiki_sent.jsonl`, 4,000 sentences.
- **The toy-leaf harness for exactly this comparison**: `form_ear_probe.py` — two arms on the same wordings and the same life, labels as in birth, class-mean and nearest-wording controls on each arm's own numbers [code form_ear_probe.py:50-74, 86-98]. A third arm is one more `(name, S, A)` tuple [code :86].
- **Her readout**: `classify(x, k_reject)` returns best class and its margin, −1 under the reject floor [code mixed.py:1636-1649]; labels: `LabelTapBank` [code labels.py:48], `_supervise` moves a labelled row to the best class whose majority matches [code mixed.py:681-687]; `member_names()` used as the reply [code form_ear_probe.py:72-73].
- **Discrete columns have their own placement**: `theta_discrete(level, k)` [code trioron/pcll/receptor.py:18-26].
- **The frame**: `quantize` is per moment, lo = min(row min, 0), hi = row max [code trioron/core/receptor.py:32-39]. So in a row of values in 0..1 with one column fixed at 1, every column gets the same pockets in every moment. [guess: that the canonical translation (mixed.py:313-329) is then the identity.]
- **Draft already on record**: plan §17 (stage 4a, "she asks"; not signed) names the same loop; this draft replaces its item 1.

## 2. The design
### 2.1 Three feeds, each column meaning one thing in 0..1
**A. Qwen's yes-probability on a fixed list of questions (the "panel").** For a text T and a fixed question Q_j, the prompt is `T` then `Q_j Answer Yes or No.`; the column is p(Yes)/(p(Yes)+p(No)) at the next token. About 16 questions, written once and never changed, chosen for ROUTING, not for meaning in general: is it about the one spoken to / about the speaker / about a third thing; does it ask for a name / a person / a time / a place / a number / a reason; is it a question at all; a greeting; a request to do something; would an encyclopedia hold the answer; does it need working out; is it about something that happened today.
  - Cost: put T first so it is decoded once and kept (as `read` keeps its head, reflex.py:74-83), then ~15 tokens per question. [guess: 4-8 s per text for 16 questions on 6 threads; not measured — time 10 texts before anything else.] One-time, cached like `self_keys_rich.pt`.
  - For: columns are bounded, comparable, each readable by a person; "you" against "me" (the near-question failure, cosine .974 in the dense code [plan §16.8]) gets columns of its own.
  - Against: a 1.5B model's yes-probabilities are badly calibrated and may pile at 0 and 1 or lean to yes [guess]; a fact whose wordings split yes/no on a column becomes a class with two modes, which she reads at chance until division finds the modes (handoff §2).
**B. Scores against a short fixed list of anchors, from the read states already cached.** Column j = cosine(read state of T, read state of anchor phrase j), or better a difference of two anchors ("about you" − "about me"), mapped to 0..1 by a fixed affine.
  - Cost: no new Qwen pass on the sentences; ~20 anchor reads (~10 s). Free to try.
  - Against: it is still a projection of the dense code, only with named directions in place of PCA's. Where "me"/"you" sit at .974 the difference column will be small against noise [guess]. Honest name: a cheap middle arm, not the recommendation.
**C. Written-form flags (no model).** Discrete labelled lines: the first question word (who / what / when / where / how / why / none, one k-level column via `theta_discrete`); second person present; first person present; ends with "?"; a capitalised word not at the start; a digit; a negation; length in three levels.
  - Cost: nothing. NOT the same as `form_ear_probe`'s arm: that one hashed letter triples and folded them through a random map to 64 numbers [code form_ear_probe.py:39-47], a dense code again, and read .48 [plan §20].
  - Against: it knows no meaning: "What are you called?" and "Tell me your name." share almost no flag.
**Recommended: A + C together in one row (about 16 + 8 columns + one column fixed at 1), B run beside as a free arm.** C carries what written form settles for nothing (me / you, question word); A carries what needs reading. Kept under ~30 columns on purpose: a margin's ceiling grows as √(2W) [code mixed.py:577-579], and every column must earn its place.

### 2.2 Where she routes (classes named by labels; nothing new in her)
`fact:<id>` (reply held from what she was taught) · `ask-qwen` · `look-up` · `ask-both` · `unknown` ("I do not know that yet.") — and silence, which is not a class. A destination is a label like any reply; `birth.material` already treats "unknown" so [code birth.py:69-70].

### 2.3 What comes back, and how she reads it
A destination's answer is a SECOND moment, through a second small row (a separate toy leaf, "the reader"; not the ear), columns in 0..1:
- who answered (discrete: Qwen / library / both); what has already been tried (two flags); which hop this is (3 levels);
- Qwen's own confidence: mean token log-prob of its greedy answer, squashed [code reflex.py:105, 108-109];
- library: was anything found; share of the question's content words in the paragraph (`keywords`, no model);
- with both: share of content words the two answers have in common; Qwen asked "Do these two say the same? Yes or No" (one panel pass);
- Qwen asked of (question, answer): "Does this answer the question?" (one panel pass).
The reader's classes carry the labels `give-it` · `try-the-other` · `unknown`. The answer's TEXT is passed to the person by the world; she never produces or edits it (Rocky's direction).

### 2.4 How the exchange stops
- She stops it: the reader lands in `give-it` or `unknown`.
- The world stops it: at most 3 hops, an absolute guard like the day budget (rule 9), reported whenever it fires. **This does NOT fit her:** she has nothing for time (handoff §2), so "already tried" and the hop count must be laid out as columns by the world. The loop is the world's; only the choices in it are hers.

### 2.5 RESOLVED / FRUSTRATED / EMPTY
- RESOLVED (one class leads): its label is carried out.
- FRUSTRATED (the two best classes carry different labels and their gap is inside its band): both are done — two destinations asked (`ask-both` without being taught it), or, between a fact and `unknown`, the matron is asked. **Not exposed per moment today:** `_margins` keeps only the best class [code mixed.py:545-575]; the three states are computed per period on the accumulator [code resolve.py:81-105]. A read of the top two for one row is needed. [guess: a readout, not a change of her rules; rule 25 — Rocky's call.]
- EMPTY (under the floor, `classify` gives −1): she says nothing. In teaching the matron then replies and that is a label. In use, silence may be sent to the library by the world and shown as such. **Conflict to rule on:** rule 20 says "I do not know" is a learned reply, not a threshold; so `unknown` stays a class taught on untaught things, and EMPTY → look-up is a default of the world, not her saying anything.

## 3. Taught as a stream
- **One moment** = one text through the feed (router leaf), or one returned answer through the reader's row. Text going by unaddressed and silence fill the rest of a day, as in `form_ear_probe.life` [code :53, 59-70].
- **The order**: she replies first from the label her class holds [code birth.py:74-78]; then the matron replies to what she actually did, and that reply is the label on that same moment, inside her ordinary sitting [code form_ear_probe.py:68-70]. For a destination the label is the destination that was right for that wording; for the reader, whether the answer given was right (the matron checks it against the library, plan §17 item 2).
- **"I do not know"** is taught on things she is not taught and that neither source holds, said AS OFTEN as the facts: the `balance` copy showed correction separates corrected near questions only then (.88 against .67) [plan §16.8]. Near questions (me for you) are corrected to `unknown` each time she answers them with the fact (rule 21).
- **Order of things**: herself, then the matron, then her world (rule 19); a new thing opens only when nothing she has is hungry [code birth.py:99-100]. Destinations come after the six self facts hold: first `unknown`, then `look-up`, then `ask-qwen`, then the reader.
- **Never told**: which columns matter; the list of destinations in advance; that anything is simulated (rule 1); the answer's correctness before she has chosen; nothing in batch, nothing frozen (rule 10).

## 4. The smallest first trial (toy leaves; no organism, no copy)
One script on the pattern of `form_ear_probe.py`, the same life for every arm, 4 seeds, `MATERIAL=_rich`.
- **Arms (same sentences, same days, same labels)**: `dense` = today's 64 numbers; `panel+form` = A+C (recommended); `anchors` = B; `form` = C alone. Each read blurred in 2 steps as her ear is and also sharp, so blur is not confused with the feed.
- **Step 0, read-only, minutes, before any leaf lives**: on each arm's numbers, the controls alone. If the class mean on `panel+form` is far under `dense` (.92 [plan §20]), the panel's questions are wrong and no leaf need run.
- **Read, per arm and seed**:
  1. two wordings of one fact fall in one class (pairs of taught, and of the 36 never heard), with a k-means of as many classes as she holds;
  2. unheard wordings answered right (36), against class mean and nearest taught wording;
  3. near questions AFTER correction, as rule 21 measures: taught near questions asked again after resting, kept apart from the fact (today .15-.33, `balance` .88 [plan §16.8]); needs near questions said as often as facts in every arm;
  4. near and other questions never heard (today at the control, .30);
  5. classes held, classes used, silent share.
- **Controls on the same numbers**: class mean (cosine), nearest taught wording, k-means of as many classes. **Qwen alone, no router**: the six facts in its system prompt, asked each held wording, scored for the right fact or "I do not know" (~120 short answers, ~5 min [guess]). Expect it to be near 1.0 at six facts [guess]; say so beforehand: her worth is not beating Qwen at six facts but growing without a prompt that must hold everything, and that is NOT measured by this trial.
- **Sizes**: 423 wordings + 300 ambient sentences (a fixed subset of the 4,000; the full set would cost ~6 h of panel passes [guess]) = 723 texts × 16 questions.
- **Cost [guess, to be timed on 10 texts first]**: panel pass ~1 h once, Qwen ~1.8 GB, alone on the machine; leaves: 4 arms × 4 seeds × 40 days of 96 moments, minutes each [guess — the s073 probe's time was not read]. Destinations and the reader are a SECOND trial, only if this one separates the arms.
- **What would count** (proposal; bars are Rocky's): `panel+form` reaches its own class mean on unheard wordings (dense: .73 against .92 on toy leaves [plan §20]) and beats `dense` on read 3 on all four seeds.

## 5. Not known, risks, Rocky's decisions
- **Not shown that the dense code is the cause.** A class mean reads .92 from the same 64 numbers, so the facts DO have distinct centres there, which is the form a signature holds; and with richer material and the fourth organ her ear reached .92 [plan §16.8]. The trial may find no difference. Blur, per-moment contrast and how division groups a stream are equally suspect.
- **Where the design does not fit her.** (1) Word order and relations: "Who made you?" / "Who did you make?" differ in no flag; only Qwen's panel can carry it, so all meaning that needs order is Qwen's reading, not hers. (2) Classes that are a combination of columns (about-you AND asks-a-name) are fine when each has its own centre, but a destination defined by an XOR of columns is read at chance (handoff §2). (3) No time: the loop is the world's (2.4). (4) The panel is fixed for life (rule 24): a question missing from it cannot be learned later; a wider world may need a new panel, i.e. a new organism.
- **Risks.** Yes-probabilities saturated or yes-biased; the panel written by Chloe leaks her own idea of the classes into the columns (it is a hand-made sense — a 16-question panel aimed at six facts could make the trial trivially pass; the questions must be written before looking at the wordings and be about routing in general); 16 Qwen passes per text makes a live exchange 4-8 s slower [guess]; a constant column and many near-binary columns may starve receptors at genesis [guess — `PerceptionGenesis` census not read].
- **Rocky's decisions.** (a) Is a hand-written question panel an acceptable sense for her, given "senses before birth" and rule 24? (b) May Qwen be run ~1 h for the panel pass? (c) The bars of §4. (d) Whether EMPTY → look-up by the world breaks rule 20. (e) Whether a per-moment read of the top two classes is a readout or a rule change (rule 25). (f) Whether the reader is a second leaf (an organ) or columns in the same row. (g) Who writes the panel's questions, and whether he reads them first.
