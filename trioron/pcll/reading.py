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
                 by_margin: bool = False) -> Reading:
    """The reading for moments already in phasor form. Z [N, F] unit
    phasors, T [C, F] class signatures."""
    n, c = len(Z), T.shape[0]
    sig = ((T.abs() ** 2).sum(-1) / 2).sqrt().clamp_min(1e-9)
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
            g_sig = ((D.abs() ** 2).sum(-1) / 2).sqrt()
            g = (z * D.conj()).real.sum(-1)
            gap[i:i + rows] = torch.where(
                g_sig > 1e-6, g / g_sig.clamp_min(1e-9), torch.zeros_like(g))
            second[i:i + rows] = b
    state = torch.full((n,), RESOLVED_M, dtype=torch.long)
    state[gap <= k] = FRUSTRATED_M
    state[margin < k] = EMPTY_M
    return Reading(top, second, margin, gap, state)


def read_moments(mixed, x: torch.Tensor, *, k: float = 3.0) -> Reading:
    """The reading of a ``MixedStreamController`` for rows ``x``."""
    q = mixed.pockets_of(x)
    Z = torch.exp(1j * 2 * math.pi * q / N_QUANTA)
    return read_phasors(Z, mixed.templates(), k=k,
                        by_margin=bool(mixed.member_margin and mixed._skeptical))
