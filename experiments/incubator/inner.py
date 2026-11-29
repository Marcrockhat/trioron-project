"""Numa and Mima read from her own distinctions (plan §22; Rocky s074: "there's internal state
that can be calculated to calculate the mima and numa").  Kept BESIDE a body by a driver;
nothing in her reads it and division is never decided by it ("it will be a loop").

A standing set of moments she has lived is read again after every day, with no learning.
Per organ, every pair of moments is together (one class) or apart.
    gained   together yesterday, apart today
    lost     apart yesterday, together today
    Numa     gained REST days ago and still apart today   (it stayed on re-test)
    Mima     gained REST days ago and together again today (it went away)
Moments enter the set on the day they are lived; a pair has a history from the day both are in.

    led = Inner(X0)                 X0 = moments from her life so far, [n, 148]
    led.add(X_today)                a sample of the day she just lived
    row = led.read(body)            after her day; returns the day's counts per organ
"""
from __future__ import annotations
import torch

REST = 3                    # days a gained distinction rests before it is asked again (Chloe's value)
ORGANS = ("ear", "soma")    # the sense of change reads consecutive moments; not read here


class Inner:
    def __init__(self, X0: torch.Tensor, rest: int = REST):
        self.X, self.rest = X0.clone(), rest
        self.n0 = len(X0)                       # the moments from before the trial: the same in every arm
        self.cls: dict = {k: [] for k in ORGANS}  # per day: the class of every moment then in the set
        self.rows: list = []

    def add(self, X: torch.Tensor) -> None:
        self.X = torch.cat([self.X, X])

    @staticmethod
    def _tog(c: torch.Tensor, n: int) -> torch.Tensor:
        c = c[:n]
        return (c[:, None] == c[None])[torch.triu(torch.ones(n, n, dtype=torch.bool), 1)]

    def read(self, body) -> dict:
        row = {}
        for k in ORGANS:
            h = self.cls[k]
            h.append(body.read(self.X, k)[0].clone())
            out = {"classes_used": int(h[-1].unique().numel())}
            for name, n_of in (("", len), ("old_", lambda c: self.n0)):       # every moment in the set / only those from before the trial
                if len(h) >= 2:
                    n = n_of(h[-2]); a, b = self._tog(h[-2], n), self._tog(h[-1], n)
                    out[name + "gained"], out[name + "lost"] = int((a & ~b).sum()), int((~a & b).sum())
                if len(h) >= self.rest + 2:
                    n = n_of(h[-self.rest - 2])
                    a, b, c = (self._tog(h[i], n) for i in (-self.rest - 2, -self.rest - 1, -1))
                    g = a & ~b
                    out[name + "numa"], out[name + "mima"] = int((g & ~c).sum()), int((g & c).sum())
            row[k] = out
        self.rows.append(row)
        return row
