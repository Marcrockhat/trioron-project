"""Response — an organ's classes made where the response changes (plan §32; Rocky s075: "It should be one").

A class is something that directs a correct response.  So an organ that has lived acts is not asked whether a division is
COHERENT but what it is FOR.  The organ does not know what a feeling is: whoever raises her hands it, for every moment she
has lived, the class it fell in, the act that followed, and what followed that act (``gain``, lower = better for her; the
search looks LOOK moments ahead).  This replaces §30's rule (DA-DD), which failed; git keeps it (65517f5).

  RA  opposed  two acts oppose when they move one column opposite ways (each against staying still, ZC standard errors).
               A cut is scored by the difference between two opposed acts on each of its sides; an act with no opposite
               is scored against still.
  RB  columns  only the columns her acts change (the same ZC) are cut, singly and in pairs at WEIGHTS.
  RD  bar      each search is repeated NULL times with her columns shifted in time against her acts and what followed;
               a cut is accepted only above the best of those.  A node searched again on a later day keeps the best
               of all its shifted searches as its bar (else a node tried daily passes by the luck of 20 draws).  Score of a cut: the least of the measure over her even
               and her odd days, when both point the same way.
  RE  cell     a winning pair becomes a real cell (the composer's linear cell, with its weight); the cut is on its column.

Where: at a NODE of her class tree, over every moment under it, the largest nodes first, the root first of all (at most
NODES a day).  A node once cut is not searched again; the search goes on below it.  What a found cut does:
  Q   the leaves under the node are replaced by two classes, the two sides of the cut (her newest moments on each side)
  P   each leaf under the node that straddles the cut is divided at it
No folding: a cut once made is not undone.

``mark`` proposes, once a day; the learner carries the proposals out at its next boundary
(``MixedStreamController._respond``).  While this rule is on an organ, its coherence divisions, coherence cells and the
fourth organ's trial are not run.  Values: ZC, LOOK, NULL, WEIGHTS from §31-32 (signed); MIN_N, CUTS, NODES, MIN_ROWS,
MAX_CELLS are Chloe's.
"""
from __future__ import annotations

import torch

from trioron.pcll import N_QUANTA
from trioron.pcll.composer import ComposerSpec
from trioron.pcll.division import BUF

ZC, NULL, LOOK = 5.0, 20, 8       # an act changes a column; time-shifted searches that set the bar; moments the search looks ahead
MIN_N = 5                         # lived times in a cell (side x act) before it says anything
CUTS = 7                          # cuts tried per column: its 1/8 ... 7/8 quantiles within the node
NODES, MIN_ROWS = 3, 400          # nodes searched a day; moments a node needs to be searched
MAX_CELLS = 6                     # cells this rule may grow in an organ
WEIGHTS = tuple((a, s * b) for a, b in ((1.0, 1.0), (1.0, 0.5), (0.5, 1.0), (1.0, 1 / 3), (1 / 3, 1.0)) for s in (1, -1))


def _cells(S: torch.Tensor, w: torch.Tensor, g: torch.Tensor):
    """Over the rows ``w`` (0/1), for each side column of ``S`` [n, m] and its complement: (count, mean, variance of the mean)."""
    out = []
    n1, s1, q1 = S.T @ w, S.T @ (w * g), S.T @ (w * g * g)
    for n, s, q in ((n1, s1, q1), (w.sum() - n1, (w * g).sum() - s1, (w * g * g).sum() - q1)):
        mean = s / n.clamp(min=1)
        out.append((n, mean, ((q - n * mean ** 2) / ((n - 1).clamp(min=1) * n.clamp(min=1))).clamp(min=0)))
    return out


def contrast(S, act, g, rows, a: int, b: int) -> torch.Tensor:
    """[m] signed: (what follows act a less what follows act b) on side 1, less the same on side 0, in standard errors;
    0 where any of the four cells was lived under MIN_N times."""
    S = S.to(g.dtype)
    A, B = _cells(S, (rows & (act == a)).to(g.dtype), g), _cells(S, (rows & (act == b)).to(g.dtype), g)
    ok = torch.stack([c[0] for c in A + B]).min(0).values >= MIN_N
    z = ((A[0][1] - B[0][1]) - (A[1][1] - B[1][1])) / sum(c[2] for c in A + B).clamp(min=1e-12).sqrt()
    return torch.where(ok, z, torch.zeros_like(z))


def search(V: torch.Tensor, act, g, half, pairs):
    """Per column of ``V`` [n, m]: its best score over CUTS cuts and the act pairs, and the cut that gave it.  The score of
    a cut = the least of |contrast| over her even and her odd days when both point the same way (else 0)."""
    score, cut = torch.zeros(V.shape[1]), torch.zeros(V.shape[1])
    for i in range(0, V.shape[1], 64):
        v = V[:, i:i + 64]
        T = torch.quantile(v, torch.arange(1, CUTS + 1, dtype=v.dtype) / (CUTS + 1), dim=0)       # [CUTS, m]
        S = (v[:, None, :] > T[None]).reshape(len(v), -1)
        best = torch.zeros(S.shape[1])
        for a, b in pairs:
            z0, z1 = contrast(S, act, g, half == 0, a, b), contrast(S, act, g, half == 1, a, b)
            best = torch.maximum(best, torch.where(z0 * z1 > 0, torch.minimum(z0.abs(), z1.abs()), torch.zeros_like(z0)))
        top = best.view(CUTS, -1).max(0)
        score[i:i + 64], cut[i:i + 64] = top.values, T.gather(0, top.indices[None])[0]
    return score, cut


def moved(c: torch.Tensor, act: torch.Tensor, n_acts: int):
    """RA, RB.  ``c`` [N, columns] her columns at each moment, ``act`` the act that followed it.  Returns the columns her
    acts change, and the act pairs to score: every two acts that move one column opposite ways, then each act with no
    opposite against still (0)."""
    dc, a = c[1:] - c[:-1], act[:-1]
    st, z = dc[a == 0], torch.zeros(n_acts, c.shape[1])
    for k in range(1, n_acts):
        d = dc[a == k]
        if min(len(d), len(st)) >= MIN_N:
            z[k] = (d.mean(0) - st.mean(0)) / (d.var(0) / len(d) + st.var(0) / len(st)).clamp(min=1e-12).sqrt()
    cols = (z.abs() > ZC).any(0).nonzero().flatten().tolist()
    up, down = z > ZC, z < -ZC
    opposed = [(i, j) for i in range(1, n_acts) for j in range(i + 1, n_acts) if bool(((up[i] & down[j]) | (down[i] & up[j])).any())]
    alone = [(i, 0) for i in range(1, n_acts) if not any(i in p for p in opposed)]
    return cols, opposed + alone


class Response:
    def __init__(self, mode: str = "q", cell: str = "") -> None:
        assert mode in ("q", "p") and cell in ("", "canon", "lived")
        self.active, self.mode, self.seed = True, mode, 0
        # a grown cell reads its two receptors in each moment's OWN frame, the search (as first built, "") in her canonical
        # frame: not the same quantity (plan §32.8).  "canon": the learner reads the cell's column from canonical pockets
        # too.  "lived": the search scores a pair as its cell would live it (``mark`` is handed ``raw``).
        self.cell = cell
        self.cut_nodes: set = set()    # nodes of her class tree already cut by this rule
        self.bars: dict = {}           # node -> the best score any time-shifted search at it has reached, over all days
        self.cuts: list = []           # every cut carried out (the learner writes it): node, column, cut, cell, kids, score, bar
        self.done = {"cuts": 0, "divided": 0, "cells": 0}
        self.clear()

    def clear(self) -> None:
        self.proposals: list = []      # dict(node, col | None, spec | None, cut in pockets, score, bar, sides=(pockets below, above))

    def mark(self, m, q: torch.Tensor, cls: torch.Tensor, act: torch.Tensor, gain: torch.Tensor, half: torch.Tensor, n_acts: int, raw=None) -> None:
        """``q`` [N, columns] her pockets at each lived moment, ``cls`` its class (index into ``m.classes``), ``act`` the act
        that followed, ``gain`` what followed that act, ``half`` 0 / 1 = an even / odd day of hers; ``raw`` [N, receptors]
        her receptors' pockets in each moment's own frame (needed when cell = "lived")."""
        self.clear()
        lived = self.cell == "lived"
        assert not lived or raw is not None
        co = (raw / N_QUANTA - 0.5).float() if lived else None
        F = len(m.receptor_ids)
        c, gain = (q / N_QUANTA - 0.5).float(), gain.float()
        cols, self.pairs = moved(c, act, n_acts)
        self.cols, self.tried = cols, []
        if not cols: return
        own = [j for j in cols if j < F]
        specs = [ComposerSpec("linear", i, j, w) for x, i in enumerate(own) for j in own[x + 1:] for w in WEIGHTS] if len(m.specs) < MAX_CELLS else []
        specs = [s for s in specs if s not in m.specs]
        under = {}                                         # node -> her live classes under it
        for k, cl in enumerate(m.classes):
            a = m._node.get(cl.name)
            while a is not None:
                under.setdefault(a, set()).add(k); a = m._parent_node.get(a)
        cut_sets = {frozenset(under[a]) for a in self.cut_nodes if a in under}
        cand = {}                                          # the same leaves under several nodes: the highest node stands for them
        for a, ks in under.items():
            fs = frozenset(ks)
            if a in self.cut_nodes or fs in cut_sets: continue
            if fs not in cand or m._depth[a] < m._depth[cand[fs]]: cand[fs] = a
        size = torch.bincount(cls, minlength=len(m.classes))
        rows_of = lambda fs: int(size[list(fs)].sum())
        taken, searched = set(), 0
        gen = torch.Generator().manual_seed(self.seed); self.seed += 1
        for fs in sorted(cand, key=lambda fs: (-rows_of(fs), m._depth[cand[fs]])):
            if searched >= NODES or rows_of(fs) < MIN_ROWS: break
            if fs & taken: continue
            searched += 1
            R = torch.isin(cls, torch.tensor(sorted(fs))).nonzero().flatten()
            v, a, g, h = c[R], act[R], gain[R], half[R]
            u = co[R] if lived else v                      # what a pair's cell would read
            V = torch.cat([v[:, cols]] + ([torch.stack([s.value(u[:, s.i], u[:, s.j]) for s in specs], 1)] if specs else []), 1)
            score, cut = search(V, a, g, h, self.pairs)
            b = int(score.argmax()); s, bar = float(score[b]), self.bars.get(cand[fs], 0.0)
            for _ in range(NULL if s > bar else 0):        # RD; stopped at the first shifted search that reaches her score
                k = int(torch.randint(max(1, len(R) // 10), len(R) - max(1, len(R) // 10), (1,), generator=gen))
                bar = max(bar, float(search(V.roll(k, 0), a, g, h, self.pairs)[0].max()))
                if bar >= s: break
            self.bars[cand[fs]] = bar                      # a node's bar is the best shifted search of ALL its days
            self.tried.append((cand[fs], len(R), round(s, 2), round(bar, 2)))
            if s <= bar: continue
            spec = specs[b - len(cols)] if b >= len(cols) else None
            side = V[:, b] > cut[b]
            lo, hi = spec.frame() if spec is not None else (-0.5, 0.5)
            self.proposals.append({"node": cand[fs], "col": None if spec is not None else cols[b], "spec": spec,
                                   "cut": float(N_QUANTA * (cut[b] - lo) / (hi - lo)), "score": s, "bar": bar,
                                   "sides": (q[R[~side][-BUF:]].clone(), q[R[side][-BUF:]].clone())})
            if lived and spec is not None:                 # the new cell's column of the two sides, as she will live it
                self.proposals[-1]["lived"] = tuple(spec.pockets(raw[R[w][-BUF:]].float()) for w in (~side, side))
            taken |= fs

    def follows(self, m, q: torch.Tensor, cls: torch.Tensor) -> list:
        """Does membership follow the cut (plan §32.3)?  For each cut carried out under Q whose two sides still stand:
        (column, moments of ``q`` under it, the share that fall in a class on their own side of the cut)."""
        out = []
        for r in self.cuts:
            if r.get("kids") is None or r["col"] >= q.shape[1]: continue
            where = torch.full((len(m.classes),), -1)
            for k, cl in enumerate(m.classes):
                a = m._node.get(cl.name)
                while a is not None:
                    if a in r["kids"]: where[k] = r["kids"].index(a)
                    a = m._parent_node.get(a)
            w = where[cls]
            if bool((w >= 0).any()):
                out.append((r["col"], int((w >= 0).sum()), float(((q[w >= 0, r["col"]] > r["cut"]).long() == w[w >= 0]).float().mean())))
        return out
