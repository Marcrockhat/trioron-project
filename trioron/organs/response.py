"""Response — an organ's classes made where the response changes (plan §30; Rocky s075: "It should be one").

A class is something that directs a correct response.  So an organ that has lived acts is no
longer asked whether a division is COHERENT but what it is FOR.  The organ does not know what
a feeling is: whoever raises her hands it, for every moment she has lived, the class it fell
in, the act that followed, and what followed that act (``gain``, lower = better for her).

The measure ("does"): cut the moments of a class into two sides; for an act other than still,
the ADVANTAGE of that act over staying still, on each side; the difference between the sides,
in standard errors.  A cut where it is large is a place where the response changes.

  DA  divide   the column and cut of a class with the largest "does", if it clears ZD standard
               errors in her even days AND again, the same way round, in her odd days
  DB  cell     the same over two columns combined at a few fixed weights; if such a cut beats
               the best single column's by EDGE, a real cell is grown across the two columns
               (the composer's linear cell, with a weight) and the class waits for it a day
  DC  fold     a class and its nearest kin whose advantages differ in no act by ZF standard
               errors direct the same response: one class.  What is not known to differ folds.

``mark`` proposes, once a day; the learner carries the proposals out at its next boundary
(``MixedStreamController._respond``) and they are cleared.  While this rule is on an organ,
its coherence divisions, coherence cells and the fourth organ's trial are not run.
Every value below is Chloe's (plan §30.2, DD), none derived.
"""
from __future__ import annotations

import torch

from trioron.pcll import N_QUANTA
from trioron.pcll.composer import ComposerSpec
from trioron.pcll.division import template_sim

ZD, ZF, EDGE = 3.0, 2.0, 1.0      # to divide (each half of her days); to stay apart; a cell must beat a column by
MIN_N = 5                         # lived times in a cell (side x act) before it says anything
CUTS = 7                          # cuts tried per column: its 1/8 ... 7/8 quantiles within the class
TOP, MAX_CELLS = 8, 6             # columns paired for a cell; cells this rule may grow in an organ
WEIGHTS = tuple((a, s * b) for a, b in ((1.0, 1.0), (1.0, 0.5), (0.5, 1.0), (1.0, 1 / 3), (1 / 3, 1.0)) for s in (1, -1))


def _cells(S: torch.Tensor, w: torch.Tensor, g: torch.Tensor):
    """Over the rows ``w`` (0/1), for each side column of ``S`` [n, m] and its complement: (count, mean, variance of the mean)."""
    out = []
    n1, s1, q1 = S.T @ w, S.T @ (w * g), S.T @ (w * g * g)
    for n, s, q in ((n1, s1, q1), (w.sum() - n1, (w * g).sum() - s1, (w * g * g).sum() - q1)):
        mean = s / n.clamp(min=1)
        out.append((n, mean, ((q - n * mean ** 2) / ((n - 1).clamp(min=1) * n.clamp(min=1))).clamp(min=0)))
    return out


def does(S: torch.Tensor, act: torch.Tensor, g: torch.Tensor, rows: torch.Tensor, n_acts: int) -> torch.Tensor:
    """[acts - 1, m] signed: (advantage of the act over still on side 1) - (the same on side 0), in standard errors; 0 where
    any of the four cells was lived under MIN_N times."""
    S = S.to(g.dtype)
    still = _cells(S, (rows & (act == 0)).to(g.dtype), g)
    out = []
    for a in range(1, n_acts):
        did = _cells(S, (rows & (act == a)).to(g.dtype), g)
        ok = torch.stack([c[0] for c in still + did]).min(0).values >= MIN_N
        diff = (did[0][1] - still[0][1]) - (did[1][1] - still[1][1])
        se = sum(c[2] for c in still + did).clamp(min=1e-12).sqrt()
        out.append(torch.where(ok, diff / se, torch.zeros_like(diff)))
    return torch.stack(out)


def best_cuts(V: torch.Tensor, act: torch.Tensor, g: torch.Tensor, half: torch.Tensor, n_acts: int):
    """Per column of ``V`` [n, m]: its best score and the cut that gave it.  The score of a cut = the least of |does| over her
    even and her odd days, when both point the same way (else 0), at its best act."""
    score, cut = torch.zeros(V.shape[1]), torch.zeros(V.shape[1])
    for i in range(0, V.shape[1], 64):
        v = V[:, i:i + 64]
        T = torch.quantile(v, torch.arange(1, CUTS + 1, dtype=v.dtype) / (CUTS + 1), dim=0)       # [CUTS, m]
        S = (v[:, None, :] > T[None]).reshape(len(v), -1)
        z0, z1 = does(S, act, g, half == 0, n_acts), does(S, act, g, half == 1, n_acts)
        s = torch.where(z0 * z1 > 0, torch.minimum(z0.abs(), z1.abs()), torch.zeros_like(z0)).max(0).values.view(CUTS, -1)
        best = s.max(0)
        score[i:i + 64], cut[i:i + 64] = best.values, T.gather(0, best.indices[None])[0]
    return score, cut


class Response:
    def __init__(self, cells: bool = False, fold: bool = False) -> None:
        self.active, self.cells, self.fold = True, cells, fold
        self.done = {"divided": 0, "cells": 0, "folded": 0}
        self.clear()

    def clear(self) -> None:
        self.divisions: dict = {}      # class name -> (column, cut in pockets)
        self.grow: list = []           # (ComposerSpec, class name)
        self.folds: list = []          # (folded name, survivor name)

    def mark(self, m, q: torch.Tensor, cls: torch.Tensor, act: torch.Tensor, gain: torch.Tensor, half: torch.Tensor, n_acts: int) -> None:
        """``q`` [N, columns] her pockets at each lived moment, ``cls`` its class (index into ``m.classes``), ``act`` the act that
        followed, ``gain`` what followed that act, ``half`` 0 / 1 = an even / odd day of hers."""
        self.clear()
        names, F = [c.name for c in m.classes], len(m.receptor_ids)
        c, gain = (q / N_QUANTA - 0.5).float(), gain.float()
        waits, cell = set(), None
        for k, name in enumerate(names):
            R = (cls == k).nonzero().flatten()
            if len(R) < 8 * MIN_N: continue
            v, a, g, h = c[R], act[R], gain[R], half[R]
            score, cut = best_cuts(v, a, g, h, n_acts)
            col = int(score.argmax())
            if self.cells and len(m.specs) < MAX_CELLS:
                top = score[:F].topk(min(TOP, F)).indices.tolist()
                specs = [ComposerSpec("linear", i, j, w) for x, i in enumerate(top) for j in top[x + 1:] for w in WEIGHTS]
                specs = [s for s in specs if s not in m.specs]
                s2, _ = best_cuts(torch.stack([s.value(v[:, s.i], v[:, s.j]) for s in specs], 1), a, g, h, n_acts)
                if float(s2.max()) >= ZD and float(s2.max()) > float(score[col]) + EDGE:
                    if cell is None or float(s2.max()) > cell[0]: cell = (float(s2.max()), specs[int(s2.argmax())], name)
                    waits.add(name)
                    continue
            if float(score[col]) >= ZD:
                self.divisions[name] = (col, float((cut[col] + 0.5) * N_QUANTA))
        if cell is not None: self.grow.append(cell[1:])
        if self.fold: self._folds(m, names, cls, act, gain, n_acts, set(self.divisions) | waits)

    def _folds(self, m, names, cls, act, gain, n_acts, busy) -> None:
        idx = cls * n_acts + act
        n = torch.bincount(idx, minlength=len(names) * n_acts).float()
        mean = torch.zeros_like(n).index_add_(0, idx, gain) / n.clamp(min=1)
        vom = ((torch.zeros_like(n).index_add_(0, idx, gain * gain) - n * mean ** 2) / ((n - 1).clamp(min=1) * n.clamp(min=1))).clamp(min=0)
        n, mean, vom = n.view(-1, n_acts), mean.view(-1, n_acts), vom.view(-1, n_acts)

        def differ(k, j):
            for a in range(1, n_acts):
                if min(n[k, a], n[k, 0], n[j, a], n[j, 0]) < MIN_N: continue
                d = (mean[k, a] - mean[k, 0]) - (mean[j, a] - mean[j, 0])
                if abs(d) >= ZF * float((vom[k, a] + vom[k, 0] + vom[j, a] + vom[j, 0]).clamp(min=1e-12).sqrt()): return True
            return False

        chain, under = {}, {}
        for k, name in enumerate(names):
            nid = m._node.get(name)
            a = m._parent_node.get(nid) if nid is not None else None
            chain[k] = []
            while a is not None:
                chain[k].append(a); under.setdefault(a, set()).add(k)
                a = m._parent_node.get(a)
        size, taken = n.sum(1), set()
        for k in sorted(range(len(names)), key=lambda k: float(size[k])):
            if k in taken or names[k] in busy: continue
            for a in chain[k]:
                kin = [j for j in under[a] if j != k and j not in taken and names[j] not in busy and len(m.bufs[j])]
                if not kin: continue
                j = kin[0] if len(kin) == 1 or not len(m.bufs[k]) else max(kin, key=lambda j: template_sim(m.bufs[k], m.bufs[j]))
                if not differ(k, j):
                    small, big = (k, j) if size[k] <= size[j] else (j, k)
                    self.folds.append((names[small], names[big])); taken |= {k, j}
                break                                  # only her nearest kin is asked
