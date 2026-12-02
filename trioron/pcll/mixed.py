"""Mixed-stream controller — the division consumer.  [D12]

See docs/design/mixed_stream_growth.md §2. The mixed-stream regime
(Rocky, s031): the stream arrives shuffled, no labels, no class
boundaries; a period is a window of stream samples. Period 1
(PerceptionGenesis) spawns perception and births the ONE blurred
world-class; this controller takes over from period 2 and consumes the
council's discrimination decisions — `StressRouter.decide(FRUSTRATED)`
finally has a consumer (the s031 diag found 14 signals dropped).

Per boundary meeting:

  1. members  — each window sample joins its best-matched class
                (matched filter against buffer-mean templates) and
                enters that class's ROLLING buffer.
  2. judgment — the council trials a division on every judgable buffer
                (division.try_divide); any accepted candidate means the
                world is still blurred → the period is FRUSTRATED.
  3. economy  — stress.settle(last) then stress.decide(status); a
                DISCRIMINATION decision routes to the progenitor.
  4. execute  — the progenitor commits the divisions: parent astrocyte
                retires (DORMANT, lineage kept via arena.parent),
                two sibling classes are born with fresh astrocyte rows.
                Structural contract [D11]: division grows bookkeeping
                rows by design — classes are memory, not tissue.

Templates are buffer means recomputed each boundary (the probe's
semantics): accuracy lives in the structure — which buffers exist —
not in slowly-annealed weights.

Settlement is per-class [D13]: each committed division is bound to the
boundary's DISCRIMINATION decision as a subject (child_a, child_b,
split dim, acceptance floor). At the next boundary — after fresh
stream members have been assigned — the division settles success iff
BOTH children still cohere on the split dim above the floor it was
accepted at: the membership that arrives after the growth exists is
the testimony (the D9 spirit). A noise slice scatters its members and
falls below the floor; the period's global status (which exponential
discovery keeps FRUSTRATED for unrelated classes) pays and drains
nothing.
"""
from __future__ import annotations

import math
from typing import List, Optional

import torch

from trioron.core.census import census
from trioron.core.construct import Substrate
from trioron.core.receptor import N_QUANTA
from trioron.core.state import CellState

from . import composer as comp
from .controller import MeetingReport, PCLLController
from .manifold import PCLLManifold
from .division import (BUF, CLASS_CAP, GAIN_D, MIN_CHILD, MIN_MEMBERS,
                       NULL_SPLIT, template_sim, try_divide, try_merge)
from .labels import LabelTapBank
from .lockin import LockInView, deposit, matched_k, reset
from .resolve import EMPTY, FRUSTRATED, RESOLVED
from .signature import LearnedClass
from .stress import DISCRIMINATION

ROW_HEADROOM = 64   # free arena rows kept ahead of class births (uncapped envelope)
DIV_TRIES = 4   # dims judged per division when the composer arm is on
                # (§4b item 4; the division-only path keeps the M2
                # worst-dim semantics, tries=1)


EVIDENCE_ELEMS = 25_000_000   # complex elements one evidence chunk may hold
                              # (~200 MB); bounds the peak of every
                              # members × classes comparison


class MixedStreamController:
    """Attach after period 1; owns the boundary meeting for periods 2+."""

    def __init__(self, substrate: Substrate, *,
                 stress=None, adopt: Optional[PCLLController] = None,
                 composer: bool = False,
                 divide_tries: int = 4,
                 manifold: bool = False,
                 merge: bool = False,
                 consolidate: bool = True,
                 gate_k: Optional[float] = None,
                 member_margin: bool = True,
                 label_supervise: bool = True,
                 class_cap: Optional[int] = CLASS_CAP,
                 sitting_cap: bool = False) -> None:
        if sitting_cap:
            raise ValueError("the sitting cap is an organ rule (s072): set "
                             "mixed.sitting = trioron.organs.SittingCap()")
        # MEMBERSHIP-QUALITY DEFAULTS (Rocky's ruling, s033; M2
        # baseline re-recorded). The factorial said the pieces only
        # work TOGETHER, and the re-record proved it the hard way: the
        # bare pair (margin + tries=4) over-fragments past the world's
        # true mode count (103 > 96 — an M2 self-arrest violation)
        # because nothing refuses spray or retires husks. The default
        # is therefore the full validated stack: divide_tries=4 +
        # member_margin + consolidate + gate_k=3. Growth arms
        # (composer/merge/manifold) stay opt-in — they have their own
        # gates. tries=1 + member_margin=False + consolidate=False +
        # gate_k=0 reproduces the pre-s033 M2 numbers exactly.
        self.substrate = substrate
        self.stress = stress
        self.divide_tries = divide_tries
        # Live-class envelope guard. Division self-arrests on its own
        # criterion; the cap is a backstop. None/0 = uncapped — the
        # s036 ruling is to bench BOTH arms (capped vs uncapped) since
        # the 128 was never derived (s035 audit Q4).
        self.class_cap = class_cap if class_cap else None
        # ORGAN RULES (trioron/organs/, s072). The core names no rule and
        # imports none: these are three empty places a body may fill on
        # its organs, each read with getattr so an organism saved before
        # a place existed is unchanged. None = the core's own behaviour.
        #   sitting  which classes are judged at a boundary (organs/sitting.py)
        #   numa     a division's children on trial in place (organs/numa.py)
        #   court    a division is tried elsewhere first: candidates are
        #            handed over and only what is returned is carried out
        #            (organs/fourth.py)
        #   response cuts proposed from what her acts are followed by,
        #            at nodes of the class tree; while on, the coherence
        #            judges and the court rest (organs/response.py)
        self.sitting = None
        self.numa = None
        self.court = None
        self.response = None
        self.receptor_ids = substrate.scheduler._plan.receptor_ids
        if self.receptor_ids.numel() == 0:
            raise ValueError("substrate has no RECEPTOR cells")
        n = int(self.receptor_ids.numel())
        # Adopt the period-1 controller's world: codec, read set, the natal
        # world-class (already astrocyte-backed) — one organism, one history.
        self.codec = adopt.codec if adopt is not None else None
        self.codec_levels = adopt.codec_levels if adopt is not None else {}
        self.read_mask = (adopt.read_mask.clone() if adopt is not None
                          else torch.ones(n, dtype=torch.bool))
        self._world: Optional[LearnedClass] = (
            adopt.learner.classes[0]
            if adopt is not None and adopt.learner.classes else None)
        self.periods = adopt.periods if adopt is not None else 0
        self.classes: List[LearnedClass] = []
        self.bufs: List[torch.Tensor] = []        # per-class rolling phasors
        self._window: List[torch.Tensor] = []     # this period's pockets
        self._births = 1                           # u1 = the world class
        self._lineage: dict = {}                   # child name → parent astrocyte
        # Canonical-frame registry (D10): per-sample contrast pockets are
        # translated into one canonical frame before membership and division —
        # frames move per sample by design (the receptor encodes contrast);
        # buffers must not mistake frame motion for mode structure (the s021
        # trigger lesson). The canonical frame is the running EXTREMES (not
        # the mean — a mean frame clamps true values to the pocket edges and
        # the clamp pileup divides forever), frozen at the genesis boundary:
        # the world window's extremes are the population's, causally.
        self._continuous = (
            substrate.arena.receptor_levels[self.receptor_ids.long()] < 2)
        self._flo = float("inf")       # running min of per-sample lo
        self._fhi = float("-inf")      # running max of per-sample hi
        self._frozen = False
        # ── composer arm [D14+§4b] ────────────────────────────────
        if composer and stress is None:
            raise ValueError("the composer arm settles through the "
                             "stress economy — pass a StressRouter")
        self.composer = composer
        self.specs: List[comp.ComposerSpec] = []   # live composed dims
        self.composer_cells: List[int] = []        # arena cells, specs order
        self._watch: List[comp.ComposerPending] = []   # unsettled spawns
        self._to_prune: List[comp.ComposerPending] = []
        self._trial_seed = 0
        # lineage forest over class names (family pools, FAMILY_DEGREE)
        self._node: dict = {}          # class name → node id
        self._parent_node: dict = {}   # node id → parent node id | None
        self._depth: dict = {}
        self._next_node = 0
        # ── manifold adapter [D15] ────────────────────────────────
        # Per-class μ/σ sketches over pocket space, riding the class
        # astrocyte rows. Consumers: post-quiescence annealing (buffer
        # re-anchor), σ-likelihood readout (the gate runner composes it
        # from pockets_of + manifold.log_likelihood), replay/ship-wake.
        self.manifold: Optional[PCLLManifold] = (
            PCLLManifold(substrate.arena) if manifold else None)
        # freeze: deployment mode — no divisions, no trials; membership,
        # deposits, sketch updates and annealing continue (the s031
        # freeze-decay scenario, M5 gate)
        self.freeze = False
        # ── merge consumer [D18] ──────────────────────────────────
        # The inverse judgment: lineage-local fragment pairs whose UNION
        # fails the split-vs-keep criterion are duplicates the matched
        # filter split across two templates — collapse them. Structure
        # maintenance (council judgment), not growth: no vote transfer.
        self.merge = merge
        # ── membership quality [D20] ──────────────────────────────
        # (a) consolidate: one EM round per quiescent boundary — pool
        #     all buffered members, reassign by current templates,
        #     regroup. Streaming membership is one-pass greedy (early
        #     members were labeled by immature templates and never
        #     revisited); letting the assignment settle recovers most
        #     of the measured headroom (probe: 0.82 → ~0.89 at the
        #     fixed point). The dream-cycle shape in PCLL space.
        # (b) gate_k: per-sample margin floor at membership — a window
        #     sample whose best margin E/σ < the threshold joins NO
        #     buffer ("belongs to nothing I know"); it still deposits
        #     to the lock-in rows (refusal is about buffers, not
        #     evidence). gate_k=None (the default) is ADAPTIVE: a
        #     perfectly coherent sample's margin ceiling is ≈ √(2W) for
        #     read width W, so the floor is GATE_FRAC·√(2W) — an
        #     absolute number is dimension-UNSAFE (3.0 worked at W=12,
        #     ceiling 4.9, but chokes a W=5 world, ceiling 3.2 — the
        #     s033 re-record found this). gate_k=0 disables; an
        #     explicit number is absolute.
        # (c) member_margin: rank membership by the resolver's margin
        #     E/σ instead of raw E — the resolve.py semantics applied
        #     to assignment (raw E is biased toward broad strong
        #     templates; the margin asks "how surprising under YOUR
        #     null"). DEFAULT True (Rocky's ruling, s033).
        # QUIESCENCE DEFERRAL (the s033 re-record's deepest finding):
        # margin and gate presume the read space already REPRESENTS
        # the classes — true once structure settles, FALSE during
        # relational discovery (a class whose coherence lives in
        # not-yet-composed dims has weak templates and low margins; an
        # always-on gate refuses exactly the members its buffers
        # needed: testbed 0.729 → 0.53). So the organism is CREDULOUS
        # while growing and SKEPTICAL once settled: margin + gate
        # activate after SETTLE_STREAK growth-free boundaries and
        # stand down whenever growth resumes. Consolidation is already
        # post-quiescence by construction.
        self.consolidate = consolidate
        self.gate_k = gate_k          # None = adaptive (see _gate_floor)
        self.member_margin = member_margin
        self._settled = 0             # consecutive growth-free boundaries
        # ── annotation carrier [s034] ─────────────────────────────
        # Labels as reference carriers (labels.py): born lazily on the
        # first labeled observe() row; write-only from learning's side.
        self.label_taps: Optional[LabelTapBank] = None
        # ── label-supervised consolidation [s034b, DEFAULT ON] ────
        # The first deliberate label->learning touch (Rocky's ruling):
        # a LABELED member routes to the best-matched class whose
        # TRUSTED majority label matches its own — at ingress and
        # inside consolidation — overriding the matched filter and the
        # margin gate (a label is EVIDENCE, not a statistic, so
        # quiescence deferral does not apply; the maturity floor
        # LABEL_TRUST_N guards cold majorities instead). Members carry
        # per-member label tags (self.tags, parallel to self.bufs)
        # through division/merge/consolidation/annealing. With no
        # labels supplied everything reduces to the pre-s034b path
        # exactly (gate A).
        self.label_supervise = label_supervise
        self.tags: List[torch.Tensor] = []        # per-class member tags
        substrate.attach_pcll(self)

    def _new_node(self, name: str, parent_name: Optional[str]) -> None:
        nid = self._next_node
        self._next_node += 1
        par = self._node.get(parent_name) if parent_name else None
        self._node[name] = nid
        self._parent_node[nid] = par
        self._depth[nid] = 0 if par is None else self._depth[par] + 1

    # ── streaming ─────────────────────────────────────────────────

    def observe(self, x: torch.Tensor, labels=None) -> torch.Tensor:
        """One batch through the substrate forward path; keeps the
        per-sample pockets + frames for the boundary's membership step.
        Spawned composer cells computed their composition IN the forward
        pass — their activations quantize through each spec's fixed
        static frame and deposit into their own lock-in rows [D14].

        `labels` (optional, sparse): per-row label string or None —
        the annotation carrier [s034]. Labeled rows deposit into the
        learning channel IDENTICALLY to unlabeled ones (above); the
        label additionally routes the row's value-phasor into the
        LabelTapBank at the boundary. Write-only from learning's side
        — nothing downstream of this line reads the bank."""
        if labels is not None and len(labels) != x.shape[0]:
            raise ValueError("labels must align with the batch rows")
        if self.codec is not None:
            x = self.codec(x)
        y = self.substrate.forward(x)
        sched = self.substrate.scheduler
        q = sched._last_receptor_q
        deposit(self.substrate.arena, self.receptor_ids, q)
        qc = None
        if self.composer_cells:
            qc = self._composed(sched, q, sched._last_receptor_frame)
            deposit(self.substrate.arena,
                    torch.tensor(self.composer_cells), qc)
        frame = sched._last_receptor_frame
        self._window.append((q.clone(),
                             None if frame is None
                             else (frame[0].clone(), frame[1].clone()),
                             qc,
                             list(labels) if labels is not None else None))
        if frame is not None and not self._frozen:
            self._flo = min(self._flo, float(frame[0].min()))
            self._fhi = max(self._fhi, float(frame[1].max()))
        return y

    def _composed(self, sched, q: torch.Tensor, frame) -> torch.Tensor:
        """The composed columns of one batch. As built [D14]: each cell's
        forward-path activation through its static frame — the cell reads
        its two receptors in each moment's OWN frame. Opt-in (plan §32.9,
        Rocky s077; a response rule with cell = "canon"): the same
        composition over the CANONICAL pockets, the quantity every search
        and back-fill uses (the tissue stays; its column is read here)."""
        if getattr(getattr(self, "response", None), "cell", "") == "canon":
            qr = self._canonical(q, frame)
            return torch.stack([s.pockets(qr) for s in self.specs], dim=1)
        act = sched._last_activations[:, self.composer_cells]
        return torch.stack([self.specs[k].quantize(act[:, k])
                            for k in range(len(self.specs))], dim=1)

    def _canonical(self, q: torch.Tensor, frame) -> torch.Tensor:
        """Translate per-sample contrast pockets into the canonical frame
        (D10's affine, per sample): q' = a·q + b with
        a = (hi_s − lo_s)/(HI − LO), b = Q·(lo_s − LO)/(HI − LO).
        Exact inverse of the quantizer's per-sample map; values are interior
        by construction (the canonical frame holds the extremes). Discrete
        labeled lines are frame-free and pass through."""
        if frame is None or not math.isfinite(self._flo):
            return q.clone()
        span = self._fhi - self._flo
        if span <= 1e-9:
            return q.clone()
        lo, hi = frame
        a = ((hi - lo) / span).unsqueeze(1)
        b = (N_QUANTA * (lo - self._flo) / span).unsqueeze(1)
        qc = (a * q + b).clamp(1, N_QUANTA - 1)
        return torch.where(self._continuous, qc, q)

    # ── the boundary meeting (called by Substrate.end_task) ──────

    def period_boundary(self) -> MeetingReport:
        arena = self.substrate.arena
        read = LockInView(arena, self.receptor_ids, mask=self.read_mask)
        empty = not bool((read.margin() > matched_k()).any())
        if self._window:
            q = torch.cat([
                (self._canonical(qi, fi) if qc is None
                 else torch.cat([self._canonical(qi, fi), qc], dim=1))
                for qi, fi, qc, _ in self._window])
            window_labels: List = []
            for qi, _, _, labs in self._window:
                window_labels.extend(labs if labs is not None
                                     else [None] * qi.shape[0])
        else:
            q = torch.empty(0, len(self.receptor_ids) + len(self.specs))
            window_labels = []
        self._window = []
        # annotation carrier [s034]: labeled rows demodulate into the
        # tap bank — after canonicalization (taps live in the same
        # canonical pocket space as templates), before anything that
        # learns. The bank is lazily born on the first labeled row.
        if any(l is not None for l in window_labels):
            if self.label_taps is None:
                self.label_taps = LabelTapBank(len(self.receptor_ids))
            self.label_taps.deposit(q, window_labels)
        # per-row label tags (vocab indices; -1 = unlabeled) — the
        # deposit above registered any new labels in the vocab
        tag_row = torch.full((len(q),), -1, dtype=torch.long)
        if self.label_taps is not None:
            for i, lab in enumerate(window_labels):
                if lab is not None:
                    tag_row[i] = self.label_taps.vocab.get(lab, -1)
        Z = torch.exp(1j * 2 * math.pi * q / N_QUANTA)

        if not self.bufs:                          # genesis: the world-blur
            self._frozen = True                    # world extremes = the frame
            event, name = self._genesis(arena, Z, tag_row)
            status = EMPTY if empty else RESOLVED  # birth = comprehension
            if self.stress is not None:
                self.stress.settle(status)
                self.stress.decide(status)
            return self._report(arena, event, name, status, None, 0)

        member = self._assign(Z, tag_row)          # members → rolling buffers
        # (class x label) counts [s034]: membership and labels are
        # aligned here — annotate the class each labeled row joined
        # (refused rows skip). Write-only, like the taps above.
        if self.label_taps is not None and member is not None \
                and any(l is not None for l in window_labels):
            self.label_taps.count_members(
                [self.classes[int(m)].name if m >= 0 else None
                 for m in member], window_labels)
        self._feed_fresh(q, member)                # future deposits [D9]
        numa = getattr(self, "numa", None)
        if numa is not None and not self.freeze:   # only the world pays
            numa.receive([c.name for c in self.classes], member, Z)
        court = getattr(self, "court", None)
        if court is not None and not self.freeze:  # the world feeds the held
            court.receive([c.name for c in self.classes], member, Z,
                          self.periods)
        if self.manifold is not None and member is not None:
            for k, c in enumerate(self.classes):   # sketches eat REAL members
                rows = q[member == k]
                if not len(rows):
                    continue
                if c.name not in self.manifold.sketches:
                    self.manifold.adopt(c.name, c.cell_id, q.shape[1])
                self.manifold.update(c.name, rows)

        candidates = []                            # the council's judgment
        tries = max(self.divide_tries, DIV_TRIES if self.composer else 1)
        sitting = getattr(self, "sitting", None)
        judged = None                              # None = every class
        self._n_trials = 0
        if sitting is not None and not self.freeze:
            names = [c.name for c in self.classes]
            sitting.receive(names, member)
            judged = set(sitting.choose(names, self.periods))
        response = getattr(self, "response", None)
        resp = (response is not None and not self.freeze
                and getattr(response, "active", False))
        if not self.freeze and not resp:
            for k, b in enumerate(self.bufs):
                if judged is not None and k not in judged:
                    continue                       # left for the next sleep
                if numa is not None and numa.on_trial(self.classes[k].name):
                    continue                       # no growth on credit
                if self.class_cap is not None and \
                        len(self.bufs) + len(candidates) >= self.class_cap:
                    break                          # envelope guard, at commit
                verdict = try_divide(b, tries=tries)
                if verdict is not None:
                    candidates.append((k, verdict))

        spawns = (self._trials(dict(candidates), judged)
                  if self.composer and not self.freeze and not resp
                  else [])

        status = (EMPTY if empty
                  else FRUSTRATED if (candidates or spawns) else RESOLVED)
        grow = None
        for p in self._watch:
            p.age += 1
        if self.stress is not None:
            self.stress.settle(status, testify=self._testimony())
            grow = self.stress.decide(status)

        n_div, n_spawn = 0, 0
        if grow == DISCRIMINATION or self.stress is None:
            won = {s[0] for s in spawns}           # composer beat division
            candidates = [(k, v) for k, v in candidates if k not in won]
            records = []
            if court is not None and not self.freeze and not resp:
                # tried elsewhere: the candidates are handed over; what
                # comes back (settled earlier) is carried out now
                parents = [c.name for c in self.classes]
                candidates = court.hear(parents, self.bufs, candidates,
                                        self.periods)
            if candidates:
                tried = [self.classes[k].name for k, _ in sorted(candidates)]
                n_div, records = self._execute(arena, candidates)
                if court is not None and not self.freeze and not resp:
                    for parent, (a_, b_, _, _) in zip(tried, records):
                        court.carried_out(parent, a_, b_)
                if numa is not None:               # born on credit
                    for a_, b_, d_, f_ in records:
                        numa.born(self.periods, a_, b_, d_, f_)
            for _, spec, names, pairs in spawns:
                records += self._spawn(spec, names, pairs)
            n_spawn = len(spawns)
            if self.stress is not None:
                self.stress.attach_subjects(records)
        if resp:
            n_div += self._respond(arena, response)
        # prune AFTER execute: this boundary's division verdicts carry
        # side masks + dim indices over the pre-prune buffer width
        n_pruned = self._prune_composers()
        if sitting is not None and not self.freeze:
            sitting.done(self._n_trials, n_div, n_spawn)
        # merge consumer [D18]: structure maintenance, no vote transfer.
        # Re-merging a freshly split pair is impossible by construction:
        # their union IS the parent that just passed try_divide, so
        # try_merge rejects it — the inverted criterion is self-consistent.
        n_merge = 0
        if self.merge and not self.freeze:
            n_merge = self._merges(arena, tries)
        quiet = n_div == 0 and n_spawn == 0        # post-quiescence
        # skepticism approaches; growth → stay credulous
        self._settled = self._settled + 1 if quiet else 0
        if self.consolidate:
            if sitting is not None and not self.freeze:
                # under the sitting cap the round runs at EVERY sitting,
                # in instalments (Rocky s069): the judged classes plus a
                # few dug from the sediment
                self._consolidate_some(sitting.settle(
                    [c.name for c in self.classes], self.periods))
            elif quiet:
                self._consolidate()                # settle membership [D20a]
        if quiet:
            self._anneal()                         # then re-anchor [D15]
        if sitting is not None and not self.freeze \
                and getattr(sitting, "fold", False):
            self._fold_stale(sitting)              # letting go (sitting.py)
        if numa is not None and not self.freeze:   # Mima: taken back
            at = {c.name: k for k, c in enumerate(self.classes)}
            back = numa.verdicts(self.periods, list(at))
            if back:
                self._fold_pairs({at[d]: at[k] for d, k in back})

        return self._report(arena, "match", None, status, grow, n_div,
                            spawns=n_spawn, pruned=n_pruned,
                            merges=n_merge)

    # ── the steps ─────────────────────────────────────────────────

    def _genesis(self, arena, Z: torch.Tensor,
                 tags: Optional[torch.Tensor] = None):
        """Birth (or adopt) the one blurred world-class."""
        if self._world is not None:
            world = self._world
        else:
            world = LearnedClass("u1", torch.zeros(Z.shape[1],
                                                   dtype=torch.complex64),
                                 torch.zeros(Z.shape[1]),
                                 self.read_mask.clone())
        self.classes = [world]
        self.bufs = [Z[-BUF:]]
        self.tags = [tags[-len(self.bufs[0]):].clone() if tags is not None
                     else torch.full((len(self.bufs[0]),), -1,
                                     dtype=torch.long)]
        self._new_node(world.name, None)
        self._refresh(arena)
        return "birth", world.name

    @staticmethod
    def _evidence(Z: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """Matched-filter evidence E[i,k] = Σ_f Re(Z[i,f]·T̄[k,f]),
        row-chunked: BIT-IDENTICAL to the full broadcast (each (i,k)
        sum is over F in the same order; chunking only partitions
        rows) with bounded peak memory — the full intermediate at
        image scale (51k pooled members × 128 classes × 128 dims,
        complex64) is ~6.7 GB and killed WSL2 headroom [s034]. The
        chunks are written into ONE table (a list + cat held two)."""
        rows = max(1, int(EVIDENCE_ELEMS / max(1, T.shape[0] * T.shape[1])))
        if len(Z) <= rows:
            return (Z.unsqueeze(1) * T.conj().unsqueeze(0)).real.sum(-1)
        E = torch.empty(len(Z), T.shape[0], dtype=T.real.dtype)
        for i in range(0, len(Z), rows):
            E[i:i + rows] = (Z[i:i + rows].unsqueeze(1)
                             * T.conj().unsqueeze(0)).real.sum(-1)
        return E

    def _margins(self, Z: torch.Tensor):
        """Per-row (raw-E best class, that class's margin) — the
        matched-filter argmax (the M2 membership semantics, kept
        byte-identical) plus the resolver's exact per-observation null
        for the chosen class: σ_c = √(Σ|T_c|²/2), margin = E/σ.
        NOTE (s033, for Rocky): argmaxing E/σ INSTEAD of raw E (the
        resolver's own ranking) measured +0.051 on the M2 gate — a
        candidate default change, not taken silently.

        The members × classes table is NEVER held whole [s070]: only a
        row's best class and that class's margin are kept, so they are
        taken inside each row chunk and written in place. Bit-identical
        to the whole table; without it a full round at 172,812 members
        × 2,086 classes peaked 4.2 GB over a 177 MB organism (three
        tables alive at once) and the kernel killed an uncapped one
        near 2,700 classes."""
        T = torch.stack([b.mean(0) for b in self.bufs])
        sig = ((T.abs() ** 2).sum(-1) / 2).sqrt().clamp_min(1e-9)
        use_margin = self.member_margin and self._skeptical
        rows = max(1, int(EVIDENCE_ELEMS / max(1, T.shape[0] * T.shape[1])))
        best = torch.empty(len(Z), dtype=torch.long)
        marg = torch.empty(len(Z), dtype=sig.dtype)
        for i in range(0, len(Z), rows):
            E = self._evidence(Z[i:i + rows], T)       # one chunk, no cat
            S = E / sig
            k = S.argmax(1) if use_margin else E.argmax(1)
            best[i:i + rows] = k
            marg[i:i + rows] = S.gather(1, k.unsqueeze(1)).squeeze(1)
            del E, S, k
        return best, marg

    GATE_FRAC = 0.6     # adaptive gate floor as a fraction of the coherent
                        # ceiling √(2W) — 0.6 reproduces the validated
                        # absolute 3.0 at the 12-dim probe (ceiling 4.9)
    SETTLE_STREAK = 2   # growth-free boundaries before skepticism engages

    @property
    def _skeptical(self) -> bool:
        """Quiescence deferral: margin ranking + the membership gate
        engage only once structure has settled (see constructor note)."""
        return self._settled >= self.SETTLE_STREAK

    def _gate_floor(self, width: int) -> float:
        """The margin floor [D20b]: explicit gate_k (0 disables), or
        GATE_FRAC of the coherent-sample ceiling √(2W) — dimension-safe.
        Zero until quiescence: refusal starves DISCOVERY itself — a
        refused member can never seed a new class because division (the
        only birth path) feeds on buffered members; an always-on gate
        dropped truth coverage to 28/32 (s033). Within the skeptical
        phase, TRUST_R additionally restricts refusal to classes whose
        own templates are coherent. The complete answer — refused
        members accumulate in a divisible NURSERY — is D21, proposed."""
        if not self._skeptical:
            return 0.0
        if self.gate_k is not None:
            return self.gate_k
        return self.GATE_FRAC * math.sqrt(2 * width)

    SUPERVISE_FRAC = 0.4   # a labeled row evacuates its class when its
                           # label holds less than this fraction of the
                           # class's tagged members. Swept on the E
                           # gate (data_hard, 3 seeds, 100%-coverage
                           # strict): 0.2 -> 0.895, 0.3 -> 0.921,
                           # 0.4 -> 0.957 (peak), 0.5 -> 0.950 (starts
                           # evacuating genuine blend members); the 5%
                           # arm stays at baseline +-0.007 throughout

    TRUST_R = 0.8   # a class refuses members only when its own template
                    # is this coherent — refusal requires a trustworthy
                    # model of what membership looks like. Weak-template
                    # classes (relational structure awaiting composed
                    # dims) stay credulous PER CLASS, so axis-separable
                    # worlds gate early while relational discovery is
                    # never starved (the s033 two-world tension).

    def _assign(self, Z: torch.Tensor,
                tags: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        """Matched-filter membership against buffer-mean templates.
        Returns the per-row class index (−1 = refused by the margin
        gate [D20b]: the sample belongs to nothing known well enough
        to teach a buffer; its lock-in deposit already happened).
        Labeled rows are then SUPERVISED [s034b]: routed to the best
        class whose trusted majority matches their label — overriding
        the filter verdict AND the gate (a label is evidence)."""
        if not len(Z):
            return None
        self._sync_tags()
        member, marg = self._margins(Z)
        floor = self._gate_floor(Z.shape[1])
        if floor > 0:
            T = torch.stack([b.mean(0) for b in self.bufs])
            trusted = T.abs().mean(-1) > self.TRUST_R   # per class
            member = torch.where(~trusted[member] | (marg >= floor),
                                 member, torch.full_like(member, -1))
        member = self._supervise(Z, member, tags)
        if tags is None:
            tags = torch.full((len(Z),), -1, dtype=torch.long)
        for k in range(len(self.bufs)):
            m = member == k
            if bool(m.any()):
                self.bufs[k] = torch.cat([self.bufs[k], Z[m]])[-BUF:]
                self.tags[k] = torch.cat([self.tags[k], tags[m]])[-BUF:]
        return member

    def _sync_tags(self) -> None:
        """Tags lazily mirror the buffers: tests and probes build
        `bufs` directly — any class whose tag tensor is missing or
        misaligned gets an all-unlabeled (−1) one."""
        self.tags = [
            (self.tags[k] if k < len(self.tags)
             and len(self.tags[k]) == len(b)
             else torch.full((len(b),), -1, dtype=torch.long))
            for k, b in enumerate(self.bufs)]

    def _majorities(self) -> torch.Tensor:
        """Per-class trusted majority label for ROUTING, as a vocab
        index (−1 = immature or contested). Read from the CURRENT
        BUFFER TAGS, not the lifetime ledger: the ledger carries
        deposit-time staleness + division-inheritance smearing, which
        caps its majority fractions at ~0.45-0.59 on data_hard — below
        any sane dominance floor (measured, s034b: ledger majorities
        gave ZERO mature classes at 100% coverage). Tags are exact and
        buffer-resident; the ledger remains the NAMING readout."""
        out = []
        for t in self.tags:
            lab = t[t >= 0]
            if len(lab) < LabelTapBank.LABEL_TRUST_N:
                out.append(-1)
                continue
            vals, cnts = lab.unique(return_counts=True)
            i = int(cnts.argmax())
            frac = float(cnts[i]) / float(len(lab))
            out.append(int(vals[i])
                       if frac >= LabelTapBank.LABEL_TRUST_FRAC else -1)
        return torch.tensor(out, dtype=torch.long)

    def _supervise(self, Z: torch.Tensor, member: torch.Tensor,
                   tags: Optional[torch.Tensor]) -> torch.Tensor:
        """[s034b] Labeled rows whose current class disagrees with
        their label move to the best-matched class whose trusted
        majority MATCHES it (ranking semantics of _margins). Rows
        whose label has no mature home anywhere keep their filter
        verdict — supervision never invents classes (division does)."""
        if (not self.label_supervise or self.label_taps is None
                or tags is None or not bool((tags >= 0).any())):
            return member
        maj = self._majorities()
        # per-class tag composition: frac[k, v] of class k's TAGGED
        # members carrying label v (rows with < TRUST_N tags count as
        # immature — nothing evacuates from them)
        V = len(self.label_taps.vocab)
        frac = torch.full((len(self.bufs), V), -1.0)
        for k, tk in enumerate(self.tags):
            lab = tk[tk >= 0]
            if len(lab) >= LabelTapBank.LABEL_TRUST_N:
                frac[k] = torch.bincount(lab, minlength=V).float() / len(lab)
        T = torch.stack([b.mean(0) for b in self.bufs])
        E = self._evidence(Z, T)
        sig = ((T.abs() ** 2).sum(-1) / 2).sqrt().clamp_min(1e-9)
        S = E / sig if (self.member_margin and self._skeptical) else E
        member = member.clone()
        for t in tags[tags >= 0].unique().tolist():
            cand = (maj == t).nonzero().squeeze(1)
            if not len(cand):
                continue
            rows = (tags == t).nonzero().squeeze(1)
            cur = member[rows]
            # move on MINORITY: the row's label is a measured minority
            # (< SUPERVISE_FRAC) of its class's tagged members — it is
            # pollution there by its own evidence. Genuine blend
            # members (label fractions ~0.4-0.5) STAY (division
            # resolves blends, not routing); rows in IMMATURE classes
            # stay and mature them (moving those let one early-matured
            # class vacuum its label across all modes: naming
            # 0.752 -> 0.299, s034b); REFUSED rows stay refused
            # (rescuing them force-fed spray past the D20 gate:
            # strict 0.829 -> 0.806, s034b)
            own = torch.where(
                cur >= 0,
                frac[cur.clamp_min(0), t],
                torch.full((len(cur),), -1.0))
            need = rows[(own >= 0) & (own < self.SUPERVISE_FRAC)]
            if len(need):
                member[need] = cand[S[need][:, cand].argmax(1)]
        return member

    # ── the composer arm [D14+§4b] ────────────────────────────────

    def _feed_fresh(self, q: torch.Tensor, member) -> None:
        """Future deposits [D9]: window members assigned to a pending
        spawn's lineage extend its virgin store (receptor pockets only —
        the trial statistic recomputes the composition itself)."""
        if not self._watch or member is None:
            return
        F = len(self.receptor_ids)
        for p in self._watch:
            idxs = [k for k, c in enumerate(self.classes)
                    if c.name in p.lineage]
            if not idxs:
                continue
            m = torch.isin(member, torch.tensor(idxs))
            if bool(m.any()):
                grew = torch.cat([p.fresh, q[m][:, :F]])
                p.fresh = grew[-2 * comp.FRESH_MIN:]

    def _recover_q(self, Zcols: torch.Tensor) -> torch.Tensor:
        """Receptor pockets back from buffered phasors (exact: canonical
        q ∈ [1, 999] → angle is injective on the circle)."""
        return (torch.angle(Zcols) / (2 * math.pi) * N_QUANTA) % N_QUANTA

    def _wired(self) -> List[int]:
        """Importance-gated wiring [D14/§4b]: receptor dims on which ANY
        judgable-size class buffer coheres — noise columns never enter a
        trial; small selected buffers confabulate (failure mode 4)."""
        wired = []
        for d in range(len(self.receptor_ids)):
            if any(len(b) >= MIN_MEMBERS
                   and float(b[:, d].mean().abs()) > comp.IMPORTANCE_R
                   for b in self.bufs):
                wired.append(d)
        return wired

    def _spatial_pairs(self):
        """Touching positional sensor pairs by direction, from the
        retina's imposed positions (position = (x, y, scale); scale > 0
        marks a positional sensor — design §3.2/§3.6). Chebyshev
        touching: max(|dx|,|dy|) ≤ scale_i + scale_j. No geometry → no
        positional sensors → empty, and the CONV arm stays silent."""
        pos = self.substrate.arena.position[self.receptor_ids.long()]
        ok = (pos[:, 2] > 0).nonzero(as_tuple=False).squeeze(-1)
        dir_of, by_dir = {}, {"h": [], "v": []}
        if ok.numel() < 2:
            return dir_of, by_dir
        P = pos[ok]
        dx = P[:, 0].unsqueeze(0) - P[:, 0].unsqueeze(1)   # [n, n] j−i
        dy = P[:, 1].unsqueeze(0) - P[:, 1].unsqueeze(1)
        reach = P[:, 2].unsqueeze(0) + P[:, 2].unsqueeze(1)
        touch = (torch.maximum(dx.abs(), dy.abs()) <= reach) \
            & ((dx.abs() + dy.abs()) > 0)
        touch = torch.triu(touch, diagonal=1)
        for a_i, b_i in touch.nonzero(as_tuple=False).tolist():
            i, j = int(ok[a_i]), int(ok[b_i])
            d = "h" if abs(float(dx[a_i, b_i])) >= abs(float(dy[a_i, b_i])) \
                else "v"
            dir_of[(i, j)] = d
            by_dir[d].append((i, j))
        return dir_of, by_dir

    def _promote_conv(self, q: torch.Tensor, spec: comp.ComposerSpec,
                      taken) -> List:
        """Conv-by-reuse (council CONV arm, s036): a LINEAR winner on a
        touching sensor pair whose kernel independently re-carves at ≥
        CONV_REUSE_MIN other same-offset positions is convolution
        discovered from data — the spawn becomes a weight-tied lineage.
        Anything else stays a private cell."""
        if spec.gene != "linear":
            return []
        dir_of, by_dir = self._spatial_pairs()
        d = dir_of.get((spec.i, spec.j))
        if d is None:
            return []
        others = [p for p in by_dir[d]
                  if p != (spec.i, spec.j)
                  and comp.ComposerSpec("conv", p[0], p[1], spec.w)
                  not in taken]
        if not others:
            return []
        self._trial_seed += 1
        hits = comp.conv_reuse(q, spec, others, self._trial_seed)
        return hits if len(hits) >= comp.CONV_REUSE_MIN else []

    def _live_decisions(self) -> int:
        """Spawn decisions standing against MAX_SPAWNED: every private
        cell counts; a conv lineage counts once through its root (a
        sibling reads the root's kernel — it is coverage, not a new
        decision). Pruned cells left specs, so room frees as before."""
        a = self.substrate.arena
        n = 0
        for s, cid in zip(self.specs, self.composer_cells):
            if s.gene != "conv" or int(a.lineage_root[cid]) < 0:
                n += 1
        return n

    def _div_r(self, b: torch.Tensor, verdict) -> float:
        side, d = verdict
        return max(float(b[~side, d].mean().abs()),
                   float(b[side, d].mean().abs()))

    def _trials(self, div_verdicts: dict, judged=None) -> List:
        """The council's overproduction (§4b): per-buffer trials COMPETE
        with division (the spawn must carve better than the best split);
        then ONE family trial over lineage-sibling pools within
        FAMILY_DEGREE generations (deepest pool first) — division
        fragments manifolds into raw-separable arcs before any
        relational buffer reaches trial size, so relational wholes
        reform for the trial only. Returns [(buffer idx | -1, spec,
        lineage names)]."""
        spawns: List = []
        room = comp.MAX_SPAWNED - self._live_decisions()
        if room <= 0:
            return spawns
        wired = self._wired()
        if len(wired) < 2:
            return spawns
        taken = set(self.specs)
        # a spawned conv lineage must not re-win as private linear cells
        taken |= {comp.ComposerSpec("linear", s.i, s.j, s.w)
                  for s in self.specs if s.gene == "conv"}
        F = len(self.receptor_ids)

        for k, b in enumerate(self.bufs):          # per-buffer, vs division
            if len(spawns) >= room:
                break
            if judged is not None and k not in judged:
                continue                           # sitting cap: not its turn
            if len(b) < 4 * MIN_CHILD or \
                    float(b.mean(0).abs().mean()) >= comp.TRIGGER_R:
                continue
            self._trial_seed += 1
            self._n_trials += 1
            qb = self._recover_q(b[:, :F])
            spec, r, _ = comp.best_candidate(
                qb, wired, taken, self._trial_seed)
            if spec is None:
                continue
            dv = div_verdicts.get(k)
            if dv is not None and self._div_r(b, dv) >= r:
                continue                           # division explains better
            taken.add(spec)
            pairs = self._promote_conv(qb, spec, taken)
            for p_ in pairs:
                taken.add(comp.ComposerSpec("conv", p_[0], p_[1], spec.w))
            spawns.append((k, spec, {self.classes[k].name}, pairs))

        if len(spawns) < room:                     # ≤1 family spawn/boundary
            pools: dict = {}
            for k, c in enumerate(self.classes):
                nid = self._node.get(c.name)
                if nid is None:
                    continue
                a, deg = self._parent_node.get(nid), 1
                while a is not None and deg <= comp.FAMILY_DEGREE:
                    pools.setdefault(a, set()).add(k)
                    a, deg = self._parent_node.get(a), deg + 1
            for a in sorted(pools, key=lambda n: -self._depth[n]):
                idxs = pools[a]
                if len(idxs) < 2:
                    continue
                if judged is not None and (
                        not (idxs & judged)        # only families of the judged,
                        or self._n_trials >= 2 * len(judged)):   # and bounded
                    continue
                pool = torch.cat([self.bufs[k] for k in idxs])[-BUF:]
                if len(pool) < 4 * MIN_CHILD or \
                        float(pool.mean(0).abs().mean()) >= comp.TRIGGER_R:
                    continue
                self._trial_seed += 1
                self._n_trials += 1
                qp = self._recover_q(pool[:, :F])
                spec, _, _ = comp.best_candidate(
                    qp, wired, taken, self._trial_seed)
                if spec is not None:
                    pairs = self._promote_conv(qp, spec, taken)
                    spawns.append(
                        (-1, spec, {self.classes[k].name for k in idxs},
                         pairs))
                    break
        return spawns

    def _spawn(self, spec: comp.ComposerSpec, lineage,
               conv_pairs=()) -> List[comp.ComposerPending]:
        """Commit a winning candidate as real tissue [D11]. One spawn
        decision → one private cell, OR (conv promotion, s036) a
        weight-tied CONV lineage: the root holds the kernel and one
        sibling per reused position reads it through lineage_root
        (spec §3.4). Sibling count is bounded by the substrate ENVELOPE
        (a.allows_growth), not a constant. Every member registers its
        own composed dim and settles/prunes independently [D13/D16] —
        positions where the feature stops recurring retire alone."""
        parent = (self.stress.germline.progenitor_id
                  if self.stress is not None else -1)
        if not conv_pairs:
            src = (int(self.receptor_ids[spec.i]),
                   int(self.receptor_ids[spec.j]))
            cid = comp.spawn(self.substrate, spec, src, parent=parent)
            return [self._register(spec, cid, lineage)]
        a = self.substrate.arena
        root_spec = comp.ComposerSpec("conv", spec.i, spec.j, spec.w)
        src = (int(self.receptor_ids[root_spec.i]),
               int(self.receptor_ids[root_spec.j]))
        root = comp.spawn_conv(self.substrate, root_spec, src, parent=parent)
        out = [self._register(root_spec, root, lineage)]
        for i2, j2 in conv_pairs:
            if not a.allows_growth(add_cells=1, add_edges=2):
                break                  # the envelope bounds the map
            s2 = comp.ComposerSpec("conv", i2, j2, spec.w)
            if s2 in self.specs:
                continue
            src2 = (int(self.receptor_ids[i2]), int(self.receptor_ids[j2]))
            cid2 = comp.spawn_conv(self.substrate, s2, src2,
                                   parent=parent, root=root)
            out.append(self._register(s2, cid2, lineage))
        return out

    def _register(self, spec: comp.ComposerSpec, cid: int,
                  lineage) -> comp.ComposerPending:
        """Register one spawned cell's composed dim: buffers back-fill
        the new column from their own receptor pockets (the composition
        is a pure function of them); the stream's column comes from the
        forward path."""
        F = len(self.receptor_ids)
        self.specs.append(spec)
        self.composer_cells.append(cid)
        for k, b in enumerate(self.bufs):          # back-fill history
            qc = spec.pockets(self._recover_q(b[:, :F]))
            zc = torch.exp(1j * 2 * math.pi * qc / N_QUANTA)
            self.bufs[k] = torch.cat([b, zc.unsqueeze(1)], dim=1)
        pend = comp.ComposerPending(
            spec, cid, dim=F + len(self.specs) - 1,
            fresh=torch.empty(0, F), lineage=set(lineage))
        self._watch.append(pend)
        self._rebuild_sketches()                   # pocket space widened
        return pend

    def _testimony(self):
        """Combined settlement testimony [D13]: division records settle
        against their children's split-dim coherence (M3); composer
        spawns settle on their virgin store — the §4b trial statistic
        recomputed on members that arrived AFTER the spawn existed.
        Failures queue the hard prune [D16]."""
        divide_testify = self._division_testimony()

        def testify(subject):
            if not isinstance(subject, comp.ComposerPending):
                return divide_testify(subject)
            p = subject
            ready = (len(p.fresh) >= comp.FRESH_MIN or
                     (p.age > comp.PATIENCE
                      and len(p.fresh) >= 2 * MIN_CHILD))
            if ready:
                g = torch.Generator().manual_seed(50_000 + p.cell_id)
                _, ratio = comp.trial_ratio(p.fresh, p.spec, g)
                ok = ratio > comp.NULL_RATIO
                self._watch.remove(p)
                if not ok:
                    self._to_prune.append(p)
                return ok
            if p.age > comp.PATIENCE:              # nobody deposited
                self._watch.remove(p)
                self._to_prune.append(p)
                return False
            return None

        return testify

    def _prune_composers(self) -> int:
        """PATIENCE failures hard-retire [D16]: cell out of the forward
        path, edges masked, the composed column leaves every buffer."""
        n = len(self._to_prune)
        for p in self._to_prune:
            k = self.specs.index(p.spec)
            comp.prune(self.substrate, p.cell_id)
            del self.specs[k]
            del self.composer_cells[k]
            col = len(self.receptor_ids) + k
            self.bufs = [torch.cat([b[:, :col], b[:, col + 1:]], dim=1)
                         for b in self.bufs]
            # pending DIVISION records carry (a, b, dim, floor): a record
            # whose split dim was this column loses its evidence basis —
            # the bet DISSOLVES (no settlement, votes unmoved); records
            # right of the column shift left or they would silently
            # testify on the wrong dim (found s033: a division split on
            # a composed dim, then its composer was pruned)
            if getattr(self, "numa", None) is not None:
                self.numa.pruned(col)
            if getattr(self, "court", None) is not None:
                self.court.pruned(col)
            if self.stress is not None:
                kept = []
                for group, subject in self.stress.pending:
                    if (isinstance(subject, tuple) and len(subject) == 4
                            and isinstance(subject[2], int)):
                        a_, b_, d_, f_ = subject
                        if d_ == col:
                            continue               # basis gone — dissolve
                        if d_ > col:
                            subject = (a_, b_, d_ - 1, f_)
                    kept.append((group, subject))
                self.stress.pending = kept
        if self._to_prune:
            self._rebuild_sketches()               # pocket space narrowed
        self._to_prune = []
        return n

    # ── the merge consumer [D18] ──────────────────────────────────

    def _merges(self, arena, tries: int) -> int:
        """Collapse duplicate fragments: candidate pairs are
        LINEAGE-LOCAL (a shared ancestor within FAMILY_DEGREE of both —
        duplicates come from division), pre-filtered by template cosine
        (freshly-split children cohere at different phases on their
        split dim → cannot immediately re-merge: built-in hysteresis),
        judged by the INVERTED split-vs-keep law (try_merge: the union
        fails every acceptance floor → one class). Greedy disjoint
        merges, most-similar first. The survivor keeps both deposit
        histories: union buffer + exact pooled sketch."""
        pools: dict = {}
        for k, c in enumerate(self.classes):
            nid = self._node.get(c.name)
            if nid is None:
                continue
            a, deg = self._parent_node.get(nid), 1
            while a is not None and deg <= comp.FAMILY_DEGREE:
                pools.setdefault(a, set()).add(k)
                a, deg = self._parent_node.get(a), deg + 1
        pairs = set()
        for idxs in pools.values():
            ordered = sorted(idxs)
            for i in ordered:
                for j in ordered:
                    if i < j:
                        pairs.add((i, j))
        self._sync_tags()
        scored = []
        for i, j in pairs:
            if len(self.bufs[i]) >= MIN_CHILD and \
                    len(self.bufs[j]) >= MIN_CHILD:
                s = template_sim(self.bufs[i], self.bufs[j])
                if s >= 0.0:
                    scored.append((s, i, j))
        scored.sort(reverse=True)

        used, merged_pairs = set(), []
        for s, i, j in scored:
            if i in used or j in used:
                continue
            if try_merge(self.bufs[i], self.bufs[j], tries=tries):
                merged_pairs.append((i, j))
                used.update((i, j))

        if not merged_pairs:
            return 0
        drop = set()
        for i, j in merged_pairs:
            keep_k, drop_k = i, j                  # survivor = elder class
            ck, cd = self.classes[keep_k], self.classes[drop_k]
            self.bufs[keep_k] = torch.cat(
                [self.bufs[keep_k], self.bufs[drop_k]])[-BUF:]
            self.tags[keep_k] = torch.cat(
                [self.tags[keep_k], self.tags[drop_k]])[-BUF:]
            if cd.cell_id >= 0:                    # retire the dropped row
                arena.state[cd.cell_id] = CellState.DORMANT
                if ck.cell_id >= 0:
                    arena.parent[cd.cell_id] = ck.cell_id
            if self.manifold is not None:          # pooled histories
                self.manifold.merge(ck.name, cd.name)
            if self.label_taps is not None:        # counts pool exactly
                self.label_taps.merge_counts(ck.name, cd.name)
            for p in self._watch:                  # lineages follow
                if cd.name in p.lineage:
                    p.lineage.discard(cd.name)
                    p.lineage.add(ck.name)
            drop.add(drop_k)
        self.classes = [c for k, c in enumerate(self.classes)
                        if k not in drop]
        self.bufs = [b for k, b in enumerate(self.bufs) if k not in drop]
        self.tags = [t for k, t in enumerate(self.tags) if k not in drop]
        return len(merged_pairs)

    # ── membership consolidation [D20a] ───────────────────────────

    def _consolidate(self) -> int:
        """One EM round (the dream-cycle shape in PCLL space): pool
        every buffered member, reassign against the CURRENT templates,
        regroup the buffers. Streaming membership is one-pass greedy —
        early members were labeled by immature templates and never
        revisited; one settle-round per quiescent boundary converges
        across boundaries (probe: +0.07 at the fixed point). The
        margin gate, when set, applies here too — consolidation is
        where old pollution gets purged, not just refused. Classes
        whose buffers empty out RETIRE (consolidation revealed they
        explain nothing). Returns members moved."""
        if len(self.bufs) < 2:
            return 0
        self._sync_tags()
        sizes = torch.tensor([len(b) for b in self.bufs])
        M = torch.cat(self.bufs)
        tagM = torch.cat(self.tags)
        member, marg = self._margins(M)
        home = torch.repeat_interleave(
            torch.arange(len(self.bufs)), sizes)
        floor = self._gate_floor(M.shape[1])
        if floor > 0:
            # refusal is not evidence of non-existence: a low-margin OLD
            # member returns HOME rather than being purged — gating
            # inside consolidation otherwise shrinks weak classes below
            # the husk floor and cascades them into retirement (an M5
            # freeze-run collapsed to ~0, s033). The purge lives at
            # stream ingress only.
            member = torch.where(marg >= floor, member, home)
        # label supervision inside the EM round [s034b]: tagged members
        # whose class majority disagrees with their label move to their
        # label's best-matched home — old pollution is RELABELED, not
        # just refused (the boundary-placement lever on law 1)
        member = self._supervise(M, member, tagM)
        moved = int((member != home).sum())
        if moved == 0:
            return 0
        new_bufs, new_tags, dead = [], [], []
        for k in range(len(self.bufs)):
            m = member == k
            rows = M[m]
            new_bufs.append(rows[-BUF:])
            new_tags.append(tagM[m][-BUF:])
            if len(rows) < 5:          # a husk, not a rare mode — small
                dead.append(k)         # young fragments stay (MIN_CHILD
        self.bufs = new_bufs           # guards their judgments anyway)
        self.tags = new_tags
        if dead:
            self._retire_classes(dead)
        self._rebuild_sketches()       # membership changed everywhere
        return moved

    def _consolidate_some(self, idxs: List[int]) -> int:
        """The consolidation round in instalments (sitting cap): only the
        members of classes ``idxs`` are reassigned, against EVERY current
        template; a mover joins its new class's buffer; an emptied class
        retires. Same laws as `_consolidate` (a low-margin member returns
        home; labels supervise). Only touched sketches rebuild. Returns
        members moved."""
        if len(self.bufs) < 2 or not idxs:
            return 0
        self._sync_tags()
        sizes = torch.tensor([len(self.bufs[k]) for k in idxs])
        M = torch.cat([self.bufs[k] for k in idxs])
        tagM = torch.cat([self.tags[k] for k in idxs])
        if not len(M):
            return 0
        member, marg = self._margins(M)
        home = torch.repeat_interleave(torch.tensor(idxs), sizes)
        floor = self._gate_floor(M.shape[1])
        if floor > 0:
            member = torch.where(marg >= floor, member, home)
        member = self._supervise(M, member, tagM)
        moved = member != home
        if not bool(moved.any()):
            return 0
        touched = set(idxs)
        for k in idxs:                             # what stays, in order
            keep = (home == k) & ~moved
            self.bufs[k], self.tags[k] = M[keep], tagM[keep]
        for k in member[moved].unique().tolist():  # movers arrive
            m = moved & (member == k)
            self.bufs[k] = torch.cat([self.bufs[k], M[m]])[-BUF:]
            self.tags[k] = torch.cat([self.tags[k], tagM[m]])[-BUF:]
            touched.add(k)
        if self.manifold is not None:
            for k in touched:
                c = self.classes[k]
                self.manifold.rebuild(c.name, c.cell_id,
                                      self._recover_q(self.bufs[k]))
        dead = [k for k in idxs if len(self.bufs[k]) < 5]
        if dead:
            self._retire_classes(dead)
        return int(moved.sum())

    def _fold_stale(self, sitting) -> int:
        """Letting go (sitting.py): each class whose trace of use has faded
        is folded into its NEAREST KIN — the live class under the closest
        shared ancestor, the most alike by template if several. The
        survivor keeps its own members in front (the folded class's are
        the first to roll out of the buffer); the sketches pool exactly,
        so the folded class's whole history stays. Returns folds made."""
        if len(self.bufs) < 2:
            return 0
        names = [c.name for c in self.classes]
        due = sitting.stale(names, [len(b) for b in self.bufs])
        if not due:
            return 0
        self._sync_tags()
        chain, under = {}, {}
        for k, c in enumerate(self.classes):
            nid = self._node.get(c.name)
            a = self._parent_node.get(nid) if nid is not None else None
            chain[k] = []
            while a is not None:
                chain[k].append(a)
                under.setdefault(a, set()).add(k)
                a = self._parent_node.get(a)
        arena = self.substrate.arena
        drop, kept = {}, set()                     # folded idx → survivor idx
        for k in due:
            if k in kept:
                continue                           # it just took a class in
            for a in chain[k]:
                kin = [j for j in under[a] if j != k and j not in drop
                       and len(self.bufs[j])]
                if not kin:
                    continue
                j = kin[0] if len(kin) == 1 or not len(self.bufs[k]) else max(
                    kin, key=lambda j: template_sim(self.bufs[k], self.bufs[j]))
                drop[k] = j
                kept.add(j)
                break
        for folded, kept_name in self._fold_pairs(drop):
            sitting.folded(self.periods, folded, kept_name)
        return len(drop)

    def _fold_pairs(self, drop: dict) -> List[tuple]:
        """Fold class index k into class index j for each k → j of
        ``drop``: the survivor keeps its own members in front, the
        sketches pool exactly, the folded row goes DORMANT. Shared by
        letting go (`_fold_stale`) and the Numa rule's taking back
        (numa.py). Returns (folded name, survivor name) per fold."""
        arena = self.substrate.arena
        self._sync_tags()
        gone, out = set(), []
        for k, j in drop.items():
            ck, cd = self.classes[j], self.classes[k]
            self.bufs[j] = torch.cat([self.bufs[k], self.bufs[j]])[-BUF:]
            self.tags[j] = torch.cat([self.tags[k], self.tags[j]])[-BUF:]
            if cd.cell_id >= 0:
                arena.state[cd.cell_id] = CellState.DORMANT
                if ck.cell_id >= 0:
                    arena.parent[cd.cell_id] = ck.cell_id
            if self.manifold is not None:
                self.manifold.merge(ck.name, cd.name)
            if self.label_taps is not None:
                self.label_taps.merge_counts(ck.name, cd.name)
            for p in self._watch:
                if cd.name in p.lineage:
                    p.lineage.discard(cd.name)
                    p.lineage.add(ck.name)
            out.append((cd.name, ck.name))
            gone.add(cd.name)
        if self.stress is not None:                # bets on a folded class dissolve
            self.stress.pending = [
                (g, s) for g, s in self.stress.pending
                if not (isinstance(s, tuple) and len(s) == 4
                        and (s[0] in gone or s[1] in gone))]
        self.classes = [c for k, c in enumerate(self.classes) if k not in drop]
        self.bufs = [b for k, b in enumerate(self.bufs) if k not in drop]
        self.tags = [t for k, t in enumerate(self.tags) if k not in drop]
        return out

    def _respond(self, arena, response) -> int:
        """Carry out what the response rule proposed (organs/response.py,
        plan §32): each proposal is a cut on one column at a NODE of the
        class tree; a cut across two columns first grows its cell (real
        tissue, not on a coherence trial). Mode "q": the leaves under the
        node are replaced by two classes, the two sides of the cut, their
        buffers the moments the rule hands over. Mode "p": each leaf
        under the node that straddles the cut is divided at it. Outside
        the council: no vote is moved. Returns classes made."""
        F, made = len(self.receptor_ids), 0
        for p in response.proposals:
            under = []
            for k, c in enumerate(self.classes):
                a = self._node.get(c.name)
                while a is not None and a != p["node"]:
                    a = self._parent_node.get(a)
                if a is not None:
                    under.append(k)
            if not under:
                continue
            d, spec = p["col"], p["spec"]
            if spec is not None:
                if spec not in self.specs:
                    if not arena.allows_growth(add_cells=1, add_edges=2):
                        continue
                    for pend in self._spawn(
                            spec, {self.classes[k].name for k in under}):
                        self._watch.remove(pend)   # not on a coherence trial
                    response.done["cells"] += 1
                d = F + self.specs.index(spec)
            if d >= self.bufs[under[0]].shape[1]:
                continue
            kids = None
            if response.mode == "q":
                sides = []
                for x, q in enumerate(p["sides"]):   # widen to today's columns
                    q = torch.cat([q] + [
                        (p["lived"][x] if s == spec and p.get("lived")
                         else s.pockets(q[:, :F])).unsqueeze(1)
                        for s in self.specs[q.shape[1] - F:]], dim=1)
                    sides.append(torch.exp(1j * 2 * math.pi * q / N_QUANTA)
                                 .to(self.bufs[under[0]].dtype))
                if min(len(z) for z in sides) < MIN_CHILD:
                    continue
                like = self.classes[under[0]]
                self._retire_classes(under)
                kids = []
                for z in sides:
                    self._births += 1
                    child = LearnedClass(f"u{self._births}",
                                         torch.zeros_like(like.T),
                                         torch.zeros_like(like.m),
                                         like.active.clone())
                    self.classes.append(child)
                    self.bufs.append(z)
                    self.tags.append(torch.full((len(z),), -1,
                                                dtype=torch.long))
                    nid, self._next_node = self._next_node, self._next_node + 1
                    self._node[child.name] = nid
                    self._parent_node[nid] = p["node"]
                    self._depth[nid] = self._depth[p["node"]] + 1
                    kids.append(nid)
                    if self.manifold is not None:
                        self.manifold.rebuild(child.name, like.cell_id,
                                              self._recover_q(z))
                made += 2
            else:
                cands = []
                for k in under:
                    side = self._recover_q(self.bufs[k][:, d]) > p["cut"]
                    if min(int(side.sum()), int((~side).sum())) >= MIN_CHILD:
                        cands.append((k, (side, d)))
                n = self._execute(arena, cands)[0] if cands else 0
                response.done["divided"] += n
                made += n
            response.cut_nodes.add(p["node"])
            response.done["cuts"] += 1
            response.cuts.append({"period": self.periods, "node": p["node"],
                                  "col": d, "cut": p["cut"], "spec": spec,
                                  "kids": kids, "score": p["score"],
                                  "bar": p["bar"], "leaves": len(under)})
        response.clear()
        return made

    def _retire_classes(self, idxs: List[int]) -> None:
        """Drop classes consolidation emptied: astrocyte row DORMANT,
        sketch retired, pending settlements naming them dissolved
        (their evidence basis is gone — votes unmoved), composer
        lineages drop the name. The lineage forest keeps the node (a
        dead leaf — history, not structure)."""
        arena = self.substrate.arena
        gone = {self.classes[k].name for k in idxs}
        for k in idxs:
            c = self.classes[k]
            if c.cell_id >= 0:
                arena.state[c.cell_id] = CellState.DORMANT
            if self.manifold is not None:
                self.manifold.retire(c.name)
            if self.label_taps is not None:
                self.label_taps.retire_counts(c.name)
        for p in self._watch:
            p.lineage -= gone
        if self.stress is not None:
            self.stress.pending = [
                (g, s) for g, s in self.stress.pending
                if not (isinstance(s, tuple) and len(s) == 4
                        and (s[0] in gone or s[1] in gone))]
        drop = set(idxs)
        self.classes = [c for k, c in enumerate(self.classes)
                        if k not in drop]
        self.bufs = [b for k, b in enumerate(self.bufs) if k not in drop]
        self.tags = [t for k, t in enumerate(self.tags) if k not in drop]

    # ── the manifold adapter's consumers [D15] ────────────────────

    def _anneal(self) -> None:
        """Post-quiescence annealing: synthesize sketch deposits into
        each rolling buffer, displacing the OLDEST members — the buffer
        (and hence the buffer-mean template) re-anchors to the class's
        full deposit history instead of drifting with membership
        pollution (the s031 freeze-decay). Synthetic members never feed
        the sketches back (update uses window members only)."""
        if self.manifold is None or getattr(self, "no_anneal", False):   # probe switch (s069)
            return
        self._sync_tags()
        numa = getattr(self, "numa", None)
        for k, c in enumerate(self.classes):
            if numa is not None and numa.on_trial(c.name):
                continue                           # no replays on credit
            z = self.manifold.anneal_phasors(c.name)
            if z is None or z.shape[1] != self.bufs[k].shape[1]:
                continue
            b = self.bufs[k]
            start = max(0, len(b) + len(z) - BUF)
            self.bufs[k] = torch.cat([z, b[start:]])
            self.tags[k] = torch.cat(          # synthetics are unlabeled
                [torch.full((len(z),), -1, dtype=torch.long),
                 self.tags[k][start:]])

    def _rebuild_sketches(self) -> None:
        """Width changed (composer spawn/prune reshaped pocket space):
        re-derive every sketch from its class's rolling buffer — history
        beyond the buffer is traded for consistency (recorded in the
        adapter's module docstring)."""
        if self.manifold is None:
            return
        for k, c in enumerate(self.classes):
            self.manifold.rebuild(c.name, c.cell_id,
                                  self._recover_q(self.bufs[k]))

    # ── persistence (ship/wake rides substrate._pcll via state_dict) ─

    def state_dict(self) -> dict:
        """The learned world: classes, buffers, lineage, composer specs,
        manifold sketches, the frame registry, the vote book. Pending
        settlements are carried as-is (torch.save pickles the records);
        ship at a quiescent boundary is the intended use."""
        state = {
            "classes": [{"name": c.name, "cell_id": c.cell_id}
                        for c in self.classes],
            "bufs": [b.clone() for b in self.bufs],
            "tags": [t.clone() for t in self.tags],
            "births": self._births,
            "lineage": dict(self._lineage),
            "nodes": (dict(self._node), dict(self._parent_node),
                      dict(self._depth), self._next_node),
            "frame": (self._flo, self._fhi, self._frozen),
            "read_mask": self.read_mask.clone(),
            "periods": self.periods,
            "specs": [(s.gene, s.i, s.j, s.w) for s in self.specs],
            "composer_cells": list(self.composer_cells),
            "watch": list(self._watch),
            "trial_seed": self._trial_seed,
            "codec_levels": self.codec_levels,
        }
        if self.manifold is not None:
            state["manifold"] = self.manifold.state_dict()
        if self.label_taps is not None:
            state["label_taps"] = self.label_taps.state_dict()
        if self.stress is not None:
            state["stress"] = {
                "votes": dict(self.stress.germline.votes),
                "empty_drive": self.stress.empty_drive,
                "pending": list(self.stress.pending),
            }
        return state

    def load_state_dict(self, state: dict) -> None:
        from .signature import LearnedClass
        n = len(self.receptor_ids)
        self.classes = [
            LearnedClass(s["name"], torch.zeros(n, dtype=torch.complex64),
                         torch.zeros(n), torch.ones(n, dtype=torch.bool),
                         cell_id=s["cell_id"])
            for s in state["classes"]]
        self.bufs = [b.clone() for b in state["bufs"]]
        self.tags = ([t.clone() for t in state["tags"]]
                     if "tags" in state else
                     [torch.full((len(b),), -1, dtype=torch.long)
                      for b in self.bufs])
        self._births = state["births"]
        self._lineage = dict(state["lineage"])
        (self._node, self._parent_node,
         self._depth, self._next_node) = (dict(state["nodes"][0]),
                                          dict(state["nodes"][1]),
                                          dict(state["nodes"][2]),
                                          state["nodes"][3])
        self._flo, self._fhi, self._frozen = state["frame"]
        self.read_mask = state["read_mask"].clone()
        self.periods = state["periods"]
        self.specs = [comp.ComposerSpec(g, i, j, w)
                      for g, i, j, w in state["specs"]]
        self.composer_cells = list(state["composer_cells"])
        self._watch = list(state["watch"])
        self._trial_seed = state["trial_seed"]
        from .controller import _build_codec
        self.codec_levels = state.get("codec_levels", {})
        self.codec = _build_codec(self.codec_levels)
        if self.manifold is not None and "manifold" in state:
            self.manifold.load_state_dict(state["manifold"])
        if "label_taps" in state:
            self.label_taps = LabelTapBank(state["label_taps"]["n_dims"])
            self.label_taps.load_state_dict(state["label_taps"])
        if self.stress is not None and "stress" in state:
            self.stress.germline.votes.update(state["stress"]["votes"])
            self.stress.empty_drive = state["stress"]["empty_drive"]
            self.stress.pending = [tuple(p) if isinstance(p, (list, tuple))
                                   else p for p in state["stress"]["pending"]]
        self._refresh(self.substrate.arena)

    def _execute(self, arena, candidates):
        """The progenitor commits the council's divisions: parent retires,
        two siblings are born (new buffers, new astrocyte rows, lineage).
        Returns (count, settlement subjects [D13]) — one subject per
        division: (child_a, child_b, split dim, acceptance floor)."""
        divided = {k for k, _ in candidates}
        verdict = dict(candidates)
        self._sync_tags()
        new_classes, new_bufs, new_tags, records = [], [], [], []
        for k, (c, b) in enumerate(zip(self.classes, self.bufs)):
            if k not in divided:
                new_classes.append(c)
                new_bufs.append(b)
                new_tags.append(self.tags[k])
                continue
            side, d = verdict[k]
            floor = max(float(b.mean(0).abs()[d]) + GAIN_D, NULL_SPLIT)
            if c.cell_id >= 0:
                arena.state[c.cell_id] = CellState.DORMANT   # retire parent
            names = []
            for child_side in (~side, side):
                self._births += 1
                child = LearnedClass(f"u{self._births}",
                                     torch.zeros_like(c.T),
                                     torch.zeros_like(c.m),
                                     c.active.clone())
                new_classes.append(child)
                new_bufs.append(b[child_side])
                new_tags.append(self.tags[k][child_side])
                self._lineage[child.name] = c.cell_id
                self._new_node(child.name, c.name)
                names.append(child.name)
            for p in self._watch:                # fresh follows the children
                if c.name in p.lineage:
                    p.lineage.discard(c.name)
                    p.lineage.update(names)
            if self.manifold is not None:        # sketches follow too [D15]
                self.manifold.retire(c.name)
                for child_name, child_buf in zip(names, (b[~side], b[side])):
                    self.manifold.rebuild(child_name, c.cell_id,
                                          self._recover_q(child_buf))
            if self.label_taps is not None:      # counts follow the split
                self.label_taps.divide_counts(
                    c.name, names[0], names[1],
                    float((~side).sum()) / max(1, len(side)))
            records.append((names[0], names[1], d, floor))
        self.classes, self.bufs, self.tags = new_classes, new_bufs, new_tags
        return len(divided), records

    def _division_testimony(self):
        """[D13] Verdict for a pending division (child_a, child_b, dim,
        floor): its class's stress cleared iff BOTH children's buffers still
        cohere on the split dim above the acceptance floor, under the
        membership assigned since the division existed. Called BEFORE this
        boundary's divisions execute, so last boundary's children are
        always present."""
        by_name = {c.name: i for i, c in enumerate(self.classes)}

        def testify(subject):
            a, b, d, floor = subject
            ia, ib = by_name.get(a), by_name.get(b)
            if ia is None or ib is None:
                return None
            r_a = float(self.bufs[ia][:, d].mean().abs())
            r_b = float(self.bufs[ib][:, d].mean().abs())
            return min(r_a, r_b) > floor

        return testify

    def _refresh(self, arena) -> None:
        """Templates from buffers (the probe's semantics) + astrocyte sync:
        the class's existence, weight, and lineage are arena-visible [D11]."""
        for idx, (c, b) in enumerate(zip(self.classes, self.bufs)):
            c.T = b.mean(0)
            c.m = torch.full_like(c.m, float(len(b)))
            if c.cell_id == -1:
                # uncapped: the arena follows her, with room left for the
                # composer's spawns before the next boundary
                if arena.cursor + ROW_HEADROOM > arena.capacity and \
                        arena.envelope.max_cells is None:
                    arena.enlarge()
                try:
                    cid = int(arena.alloc(1).item())
                except RuntimeError:       # a set cell cap: no row
                    c.cell_id = -2
                    continue
                arena.forward_inclusion[cid] = False
                arena.epigenome[cid] = 0
                arena.position[cid] = torch.tensor([1.0, idx * 0.01, 0.9])
                parent = self._lineage.get(c.name, -1)
                if parent >= 0:
                    arena.parent[cid] = parent
                c.cell_id = cid
            if c.cell_id >= 0:
                arena.engagement[c.cell_id] = float(len(b))

    def _report(self, arena, event, name, status, grow, n_div, *,
                spawns: int = 0, pruned: int = 0,
                merges: int = 0) -> MeetingReport:
        self._refresh(arena)
        reset(arena, self.receptor_ids)
        if self.composer_cells:
            reset(arena, torch.tensor(self.composer_cells))
        self.periods += 1
        return MeetingReport(self.periods, None, event, name,
                             n_read=int(self.read_mask.sum()),
                             status=status, grow=grow,
                             divisions=n_div, census=census(arena),
                             spawns=spawns, pruned=pruned, merges=merges)

    # ── readouts ──────────────────────────────────────────────────

    def templates(self) -> torch.Tensor:
        """[C, F] buffer-mean templates (matched-filter readout)."""
        return torch.stack([b.mean(0) for b in self.bufs])

    def classify(self, x: torch.Tensor, k_reject: Optional[float] = None):
        """Deployment readout [D20c]: (class index, margin) per sample,
        with the explicit "belongs to nothing I know" option — index −1
        where the best margin under the per-observation null falls
        below k_reject. An organism that cannot say "unknown"
        confabulates on nonsense (the disruptor measurement: 47-58% of
        buffer impurity was force-routed spray)."""
        q = self.pockets_of(x)
        Z = torch.exp(1j * 2 * math.pi * q / N_QUANTA)
        best, marg = self._margins(Z)
        if k_reject is not None:
            best = torch.where(marg >= k_reject, best,
                               torch.full_like(best, -1))
        return best, marg

    def pockets_of(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample canonical-frame pockets through the substrate path —
        no deposits, no window, frame registry untouched (frozen-world
        eval). Composed dims read from the spawned cells' forward-path
        activations through their static frames."""
        if self.codec is not None:
            x = self.codec(x)
        self.substrate.forward(x)
        sched = self.substrate.scheduler
        qr = self._canonical(sched._last_receptor_q,
                             sched._last_receptor_frame)
        if not self.composer_cells:
            return qr
        qc = self._composed(sched, sched._last_receptor_q,
                            sched._last_receptor_frame)
        return torch.cat([qr, qc], dim=1)
