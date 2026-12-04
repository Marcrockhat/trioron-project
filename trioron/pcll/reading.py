"""The top-two reading — the resolver's trichotomy for ONE moment.

Design: docs/design/phasecyte_router.md section 2 (Rocky s078: the
reading may be built, as a readout). Spec §10.4 gives the status per
PERIOD on the lock-in accumulator; the mixed-stream membership keeps
only a moment's best class (``mixed._margins``). This module reads, for
each moment, the best class, the second, the best's margin, and the gap
between the two in its own noise band — the same two parameter-free
tests as ``resolve.Resolver.resolve`` with one deposit per column:

    E_k   = Σ_f Re(Z_f · conj T_kf)
    m_k   = E_k / √(Σ_f |T_kf|² / 2)
    gap   = Σ_f Re(Z_f · conj(T_top − T_2nd)_f) / √(Σ_f |T_top − T_2nd|²_f / 2)

    EMPTY       m_top < k          (nothing she knows clears the floor)
    FRUSTRATED  gap  ≤ k           (two fit; the gap is inside its band)
    RESOLVED    otherwise

Two bands for the gap (Rocky s079, rule 25: "2. Okay."):

  "noise"   the resolver's own: the gap against what a moment of pure
            noise would give. On a finely divided leaf every class has a
            near neighbour and no moment clears it (lived bodies: soma,
            81 columns, 111–120 classes, RESOLVED .00 — design §8).
  "spread"  the gap against the two classes' OWN spread. A signature's
            length is its tightness: a member's phasor scatters around
            T_f with E|Z_f − T_f|² = 1 − |T_f|². So

                gap = (E_top − E_2nd)
                      / √(Σ_f |T_top − T_2nd|²_f · (1 − (|T_top,f|² + |T_2nd,f|²)/2) / 2)

            — how many of their own spreads the moment sits from the
            boundary between the two. No new number: K stays the
            resolver's. The default here.

Several looks (Rocky s079: "1. yes"): Z may be [N, V, F] — V looks at the
same thing. Evidence adds over looks and every band grows as √V (her
law: what recurs adds as N, what does not as √N).

A READOUT: it goes through ``pockets_of`` (no deposit, no window, the
frame untouched) and ``templates()``; it moves no vote, no growth, no
status. ``top`` is ranked exactly as membership ranks at that time (raw
E while growing, E/σ once settled), so it equals ``classify``'s class.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from trioron.core.receptor import N_QUANTA

EMPTY_M, FRUSTRATED_M, RESOLVED_M = 0, 1, 2
STATE_NAMES = ("empty", "frustrated", "resolved")
ROW_ELEMS = 4_000_000        # rows × classes × columns held at once


@dataclass
class Reading:
    top: torch.Tensor        # [N] best class index
    second: torch.Tensor     # [N] next class index (−1 with one class)
    margin: torch.Tensor     # [N] m_top
    gap: torch.Tensor        # [N] top-vs-second, in gap-floor units (inf with one class)
    state: torch.Tensor      # [N] EMPTY_M | FRUSTRATED_M | RESOLVED_M


def read_phasors(Z: torch.Tensor, T: torch.Tensor, *, k: float = 3.0,
                 by_margin: bool = False, band: str = "spread") -> Reading:
    """The reading for moments already in phasor form. Z [N, F] unit
    phasors (or [N, V, F]: V looks at the same thing), T [C, F] class
    signatures."""
    if band not in ("spread", "noise"):
        raise ValueError(f"band must be 'spread' or 'noise', not {band!r}")
    looks = Z.shape[1] if Z.dim() == 3 else 1
    if Z.dim() == 3:
        Z = Z.sum(1)                   # evidence is linear in Z: looks add
    n, c = len(Z), T.shape[0]
    root = math.sqrt(looks)
    sig = ((T.abs() ** 2).sum(-1) / 2).sqrt().clamp_min(1e-9) * root
    T2 = T.abs() ** 2
    top = torch.empty(n, dtype=torch.long)
    second = torch.full((n,), -1, dtype=torch.long)
    margin = torch.empty(n, dtype=sig.dtype)
    gap = torch.full((n,), float("inf"), dtype=sig.dtype)
    rows = max(1, int(ROW_ELEMS / max(1, c * T.shape[1])))
    for i in range(0, n, rows):
        z = Z[i:i + rows]
        E = (z.unsqueeze(1) * T.conj().unsqueeze(0)).real.sum(-1)
        S = E / sig
        order = (S if by_margin else E).topk(min(2, c), dim=1).indices
        a = order[:, 0]
        top[i:i + rows] = a
        margin[i:i + rows] = S.gather(1, a.unsqueeze(1)).squeeze(1)
        if c > 1:
            b = order[:, 1]
            D = T[a] - T[b]
            w = D.abs() ** 2
            if band == "spread":
                w = w * (1 - (T2[a] + T2[b]) / 2).clamp_min(0)
            g_sig = (w.sum(-1) / 2).sqrt() * root
            g = (z * D.conj()).real.sum(-1)
            # no spread at all (two perfectly tight classes): any lead is
            # a clear lead; identical classes (g = 0) stay at 0
            gap[i:i + rows] = g / g_sig.clamp_min(1e-6)
            second[i:i + rows] = b
    state = torch.full((n,), RESOLVED_M, dtype=torch.long)
    state[gap <= k] = FRUSTRATED_M
    state[margin < k] = EMPTY_M
    return Reading(top, second, margin, gap, state)


def read_moments(mixed, x: torch.Tensor, *, k: float = 3.0,
                 band: str = "spread") -> Reading:
    """The reading of a ``MixedStreamController`` for rows ``x`` [N, F],
    or [N, V, F] for V looks at the same thing."""
    shape = x.shape
    q = mixed.pockets_of(x.reshape(-1, shape[-1]))
    Z = torch.exp(1j * 2 * math.pi * q / N_QUANTA)
    if x.dim() == 3:
        Z = Z.reshape(shape[0], shape[1], -1)
    return read_phasors(Z, mixed.templates(), k=k, band=band,
                        by_margin=bool(mixed.member_margin and mixed._skeptical))
