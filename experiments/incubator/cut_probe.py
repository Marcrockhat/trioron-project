"""Can the cut where the response changes be FOUND from what she lived as a kicker?  (plan §31; read-only: no body saved)

After §30.7: the reader's own cut does not clear the bar among thousands of cuts.  Two ways to make the search honest at a lower
bar, tried on her 2a days taken as ONE class:
  (c) fewer cuts   only the columns of her body sense that her own ACTS change (the next moment differs after an act from
                   after staying still, by ZC standard errors), and pairs of those at the weights of response.py
  (b) sharper      "opposed": hold against let go (the difference between the two acts, on each side of the cut) instead of
                   each act against still; and a shorter look ahead (H) for the search
The bar is not chosen: NULL times her columns are shifted in time against her acts and what followed (both keep their own
rhythm, the tie between them is cut) and the best score of the whole search is taken; the bar is the largest of those.
A cut's score = the least of the measure over her even and her odd days when both point the same way (response.py).

    VEE_HOME=<a 2a body in copies/> python3 experiments/incubator/cut_probe.py
"""
from __future__ import annotations
import os, sys
import torch
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(__file__))
import vee_body as vb
import fetal as F
from trioron.organs import response as rp
from trioron.pcll import N_QUANTA
from trioron.pcll.composer import ComposerSpec
from world import ACTIONS, HOLD_CALLS, PER_DAY

NA, HD, LG = len(ACTIONS), ACTIONS.index("hold"), ACTIONS.index("let go")
ZC, NULL = 5.0, int(os.environ.get("NULL", 20))


def contrast(S, act, g, rows, a, b):
    """[m] signed: (what follows act a less what follows act b) on side 1, less the same on side 0, in standard errors."""
    S = S.to(g.dtype)
    A, B = rp._cells(S, (rows & (act == a)).to(g.dtype), g), rp._cells(S, (rows & (act == b)).to(g.dtype), g)
    ok = torch.stack([c[0] for c in A + B]).min(0).values >= rp.MIN_N
    z = ((A[0][1] - B[0][1]) - (A[1][1] - B[1][1])) / sum(c[2] for c in A + B).clamp(min=1e-12).sqrt()
    return torch.where(ok, z, torch.zeros_like(z))


def scores(V, act, g, half, pairs):
    """Per column of V: best over its 7 cuts and over the act pairs of min(|z even|, |z odd|) when both point the same way."""
    out = torch.zeros(V.shape[1])
    for i in range(0, V.shape[1], 64):
        v = V[:, i:i + 64]
        T = torch.quantile(v, torch.arange(1, rp.CUTS + 1, dtype=v.dtype) / (rp.CUTS + 1), dim=0)
        S = (v[:, None, :] > T[None]).reshape(len(v), -1)
        best = torch.zeros(S.shape[1])
        for a, b in pairs:
            z0, z1 = contrast(S, act, g, half == 0, a, b), contrast(S, act, g, half == 1, a, b)
            best = torch.maximum(best, torch.where(z0 * z1 > 0, torch.minimum(z0.abs(), z1.abs()), torch.zeros_like(z0)))
        out[i:i + 64] = best.view(rp.CUTS, -1).max(0).values
    return out


def main():
    body = vb.Body.load(); m = body.soma.mixed
    F.own_channel(body)
    base = torch.load(F.LOG, weights_only=False)
    X, A = torch.cat(base["X"]), torch.cat(base["action"])
    felt = (X[:, F.FEEL_FULL] + X[:, F.FEEL_EMPTY]) / 3.0
    c = (m.pockets_of(body.seen("soma", body.part("soma", X))) / N_QUANTA - 0.5).float()
    nF = len(m.receptor_ids)
    # which column of her input each receptor reads (by correlation; receptors skip the columns that never move)
    S = X[:, vb.LANG if hasattr(vb, "LANG") else 64:].float()
    cz, sz = (c - c.mean(0)) / c.std(0).clamp(min=1e-6), (S - S.mean(0)) / S.std(0).clamp(min=1e-6)
    col_of = [64 + int(r.abs().argmax()) for r in (cz.T @ sz) / len(X)]
    # (c) the columns her acts change
    dc, a1 = c[1:] - c[:-1], A[1:]
    st = dc[a1 == 0]
    moved = {}
    for a in range(1, NA):
        d = dc[a1 == a]
        z = (d.mean(0) - st.mean(0)) / (d.var(0) / len(d) + st.var(0) / len(st)).clamp(min=1e-12).sqrt()
        for j in (z.abs() > ZC).nonzero().flatten().tolist(): moved.setdefault(j, []).append(ACTIONS[a])
    cols = sorted(moved)
    name = os.path.basename(os.path.normpath(vb.HOME))
    print(f"# {name}: seed {body.seed}, her {len(X) // PER_DAY} kicker days as one class ({len(X)} moments; acts lived {torch.bincount(A, minlength=NA).tolist()})")
    print(f"  columns her acts change (input column: acts), {len(cols)} of {nF}: " + ", ".join(f"{col_of[j]}: {'/'.join(moved[j])}" for j in cols))
    specs = [ComposerSpec("linear", i, j, w) for x, i in enumerate(cols) for j in cols[x + 1:] for w in rp.WEIGHTS]
    reader = ((X[:, 69] + 1) / 2 - HOLD_CALLS * ((X[:, 106] + 1) * 2).round()).float()
    gen = torch.Generator().manual_seed(body.seed)
    for H in (8, 24, 96):
        N = len(felt) - H
        cs = torch.cat([torch.zeros(1), felt.cumsum(0)])
        g, act, half = ((cs[H + 1:] - cs[1:N + 1]) / H - felt[:N]).float(), A[1:N + 1], (torch.arange(N) // PER_DAY) % 2
        cc = c[:N]
        V1 = cc[:, cols]
        V2 = torch.stack([s.value(cc[:, s.i], cc[:, s.j]) for s in specs], 1)
        for label, pairs in (("each act against still", [(a, 0) for a in range(1, NA)]), ("hold against let go", [(HD, LG)])):
            s_all, s1, s2 = scores(cc[:, :nF], act, g, half, pairs), scores(V1, act, g, half, pairs), scores(V2, act, g, half, pairs)
            sr = float(scores(reader[:N, None], act, g, half, pairs)[0])
            null1, null2, nullall = [], [], []
            for _ in range(NULL):
                k = int(torch.randint(PER_DAY * 5, N - PER_DAY * 5, (1,), generator=gen))
                null1.append(float(scores(V1.roll(k, 0), act, g, half, pairs).max()))
                null2.append(float(scores(V2.roll(k, 0), act, g, half, pairs).max()))
                nullall.append(float(scores(cc[:, :nF].roll(k, 0), act, g, half, pairs).max()))
            b1, b2 = int(s1.argmax()), int(s2.argmax())
            sp = specs[b2]
            print(f"  look ahead {H:2}, {label:22}: the reader's cut {sr:.1f} | all {nF} columns: best {float(s_all.max()):.1f} (col {col_of[int(s_all.argmax())]}), bar {max(nullall):.1f} | "
                  f"her {len(cols)} columns: best {float(s1[b1]):.1f} (col {col_of[cols[b1]]}), bar {max(null1):.1f} | pairs of them: best {float(s2[b2]):.1f} "
                  f"(cols {col_of[sp.i]}, {col_of[sp.j]}, weights {tuple(round(w, 2) for w in sp.w)}), bar {max(null2):.1f}; "
                  f"memory with held (69, 106) best {max([float(v) for s, v in zip(specs, s2) if {col_of[s.i], col_of[s.j]} == {69, 106}] or [float('nan')]):.1f}", flush=True)


if __name__ == "__main__":
    main()
