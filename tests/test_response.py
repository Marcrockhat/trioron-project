"""The response rule's search (trioron/organs/response.py, plan §32): a cut where two opposed acts change places is found
above its time-shift bar; where what follows an act does not depend on her columns, nothing is found."""
import types

import torch

from trioron.organs import response as rp
from trioron.pcll import N_QUANTA


def _life(depends: bool, n: int = 6000, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    act = torch.where(torch.rand(n, generator=g) < 0.3, torch.randint(1, 3, (n,), generator=g), torch.zeros(n, dtype=torch.long))
    c, noise = torch.zeros(n, 4), 0.03 * torch.randn(n, 2, generator=g)
    c[:, 3] = torch.rand(n, generator=g) - 0.5              # a column her acts do not change
    for i in range(n - 1):                                 # act 1 raises columns 0 and 2, act 2 raises 1 and lowers 2 (they oppose on 2)
        c[i + 1, 0] = (0.9 * c[i, 0] + (0.1 if act[i] == 1 else 0.0) + noise[i, 0]).clamp(-0.5, 0.5)
        c[i + 1, 1] = (0.9 * c[i, 1] + (0.1 if act[i] == 2 else 0.0) + noise[i, 1]).clamp(-0.5, 0.5)
        c[i + 1, 2] = (c[i, 2] + (0.1 if act[i] == 1 else -0.1 if act[i] == 2 else 0.0)).clamp(-0.4, 0.4)
    key = c[:, 0] - c[:, 1] > 0                            # the answer changes across TWO columns
    gain = 0.3 * torch.randn(n, generator=g)
    if depends:
        gain = gain + torch.where(key, 1.0, -1.0) * torch.where(act == 1, 0.2, torch.where(act == 2, -0.2, 0.0))
    return (c + 0.5) * N_QUANTA, act, gain


def _organ():
    cl = types.SimpleNamespace(name="u1")
    return types.SimpleNamespace(receptor_ids=torch.arange(4), specs=[], classes=[cl], _node={"u1": 0}, _parent_node={0: None}, _depth={0: 0})


def _mark(depends):
    q, act, gain = _life(depends)
    r = rp.Response(mode="q")
    r.mark(_organ(), q, torch.zeros(len(q), dtype=torch.long), act, gain, (torch.arange(len(q)) // 96) % 2, 3)
    return r


def test_opposed_acts_and_columns_found():
    q, act, _ = _life(True)
    cols, pairs = rp.moved((q / N_QUANTA - 0.5).float(), act, 3)
    assert cols == [0, 1, 2] and pairs == [(1, 2)]


def test_cut_found_where_the_response_changes():
    r = _mark(True)
    assert len(r.proposals) == 1
    p = r.proposals[0]
    assert p["spec"] is not None and {p["spec"].i, p["spec"].j} == {0, 1}
    assert p["node"] == 0 and p["score"] > p["bar"] and min(len(s) for s in p["sides"]) >= 25


def test_nothing_found_when_nothing_depends():
    r = _mark(False)
    assert not r.proposals and r.bars[0] >= r.tried[0][2]
