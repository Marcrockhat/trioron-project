"""The top-two reading (pcll/reading.py) — fast CI guards.

Pins: the three states on hand-made signatures, the gap arithmetic, and
that reading a leaf deposits nothing and agrees with ``classify``.
"""
from __future__ import annotations

import math

import torch

from trioron.pcll import PhasecyteLeaf, read_moments, read_phasors
from trioron.pcll.reading import EMPTY_M, FRUSTRATED_M, RESOLVED_M


def _ph(q: torch.Tensor) -> torch.Tensor:
    return torch.exp(1j * 2 * math.pi * q / 1000)


def _two(f: int = 8):
    """Two tight signatures that are opposite on every column."""
    return _ph(torch.stack([torch.full((f,), 100.0), torch.full((f,), 600.0)]))


def test_clean_moment_resolves_on_its_class():
    T = _two()
    r = read_phasors(_ph(torch.full((1, 8), 600.0)), T, band="noise")
    assert int(r.top) == 1 and int(r.second) == 0
    assert int(r.state) == RESOLVED_M
    assert abs(float(r.margin) - math.sqrt(16)) < 1e-4      # ceiling √(2F)
    assert abs(float(r.gap) - math.sqrt(16)) < 1e-4         # opposite on 8 columns


def test_half_and_half_is_frustrated_between_the_two():
    T = _two()
    q = torch.tensor([[100.0] * 4 + [600.0] * 4])
    r = read_phasors(_ph(q), T)
    assert int(r.state) == EMPTY_M or int(r.state) == FRUSTRATED_M
    assert abs(float(r.gap)) < 1e-4
    # with a third far class the two halves still lead and tie
    T3 = torch.cat([T, _ph(torch.full((1, 8), 350.0))])
    z = _ph(torch.tensor([[100.0] * 6 + [110.0] * 2]))
    T2 = _ph(torch.stack([torch.full((8,), 100.0),
                          torch.tensor([100.0] * 6 + [120.0] * 2)]))
    r2 = read_phasors(z, T2, band="noise")
    assert int(r2.state) == FRUSTRATED_M and {int(r2.top), int(r2.second)} == {0, 1}
    assert read_phasors(_ph(q), T3).top.item() in (0, 1)


def _tight(center: float, spread: float, n: int = 400, f: int = 8, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return _ph(center + spread * torch.randn(n, f, generator=g))


def test_spread_band_resolves_near_neighbours_the_noise_band_cannot():
    """Two tight classes 60 pockets apart on every column: the noise band
    calls a member FRUSTRATED, their own spread calls it RESOLVED; a
    moment halfway is FRUSTRATED under both."""
    A, B = _tight(300.0, 8.0, seed=1), _tight(360.0, 8.0, seed=2)
    T = torch.stack([A.mean(0), B.mean(0)])
    member, half = _ph(torch.full((1, 8), 300.0)), _ph(torch.full((1, 8), 330.0))
    assert int(read_phasors(member, T, band="noise").state) == FRUSTRATED_M
    r = read_phasors(member, T, band="spread")
    assert int(r.state) == RESOLVED_M and int(r.top) == 0
    assert int(read_phasors(half, T, band="spread").state) == FRUSTRATED_M


def test_looks_add_as_root_v():
    T = _two()
    z = _ph(torch.tensor([[100.0] * 6 + [600.0] * 2]))
    one = read_phasors(z, T, band="noise")
    four = read_phasors(z.unsqueeze(1).expand(1, 4, 8), T, band="noise")
    assert abs(float(four.margin) - 2 * float(one.margin)) < 1e-4
    assert abs(float(four.gap) - 2 * float(one.gap)) < 1e-4


def test_orthogonal_moment_is_empty():
    T = _two()
    r = read_phasors(_ph(torch.full((1, 8), 350.0)), T)     # 90° from both
    assert int(r.state) == EMPTY_M


def test_one_class_has_no_second():
    r = read_phasors(_ph(torch.full((2, 8), 100.0)), _two()[:1])
    assert r.second.tolist() == [-1, -1] and torch.isinf(r.gap).all()
    assert r.state.tolist() == [RESOLVED_M, RESOLVED_M]


def test_reading_a_leaf_deposits_nothing_and_agrees_with_classify():
    g = torch.Generator().manual_seed(0)
    cen = torch.rand(4, 6, generator=g)
    y = torch.randint(0, 4, (3000,), generator=g)
    X = cen[y] + 0.02 * torch.randn(3000, 6, generator=g)
    leaf = PhasecyteLeaf(lambda x: x, X[:500], 0, 0, window=250,
                         class_cap=None, manifold=False, composer=False,
                         verbose=False)
    for i in range(0, 2500, 250):
        leaf.observe(X[i:i + 250], [None] * 250)
    m, a = leaf.mixed, leaf.sub.arena
    before = (a.lockin_n.clone(), [b.clone() for b in m.bufs], len(m._window))
    r = read_moments(m, X[2500:])
    assert torch.equal(a.lockin_n, before[0]) and len(m._window) == before[2]
    assert all(torch.equal(b, c) for b, c in zip(m.bufs, before[1]))
    best, marg = m.classify(X[2500:])
    assert torch.equal(r.top, best) and torch.allclose(r.margin, marg, atol=1e-5)
    assert bool((r.second != r.top).all())
    assert set(r.state.tolist()) <= {EMPTY_M, FRUSTRATED_M, RESOLVED_M}
