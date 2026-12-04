"""The check of the two shared pieces (docs/design/phasecyte_router.md section 2):
the top-two reading for one moment, and the reference column. Toy leaves, synthetic
rows, no labels given to her. A new experiment; no organism is involved.

World: F value columns in 0..1, TRUE classes = centres + noise SD. REF=1 adds one
column held at 2.0 (jitter .001) so the frame is the same every moment.

 (i)   unseen moments of the true classes        -> RESOLVED on their class?
 (ii)  moments halfway between two true classes  -> FRUSTRATED, those two top and second?
 (iii) rows of noise (uniform 0..1)              -> EMPTY?
       control: k-means, k = her live classes, on the same rows; nearest distance d1
       and the ratio d1/d2. Compared without a threshold by AUC (her gap against the
       ratio for clean-vs-halfway; her margin against d1 for clean-vs-noise).
 (iv)  a pair of classes that differ only (a) in their largest column, (b) by scale,
       (c) by one column near the top against near zero (the circle's wrap): told
       apart with and without the reference column? k-means beside.

Classes are named by the majority truth of their lived members: measurement only.
Run from repo root:  python3 experiments/progenitor/reading_check.py
Env: SEEDS=4 N=8000 WINDOW=500 F=8 C=16 SD=0.04
"""
from __future__ import annotations
import os, sys, time
import torch
sys.path.insert(0, os.getcwd())
from trioron.pcll import PhasecyteLeaf, read_moments
from trioron.pcll.reading import STATE_NAMES

E = lambda k, d: type(d)(os.environ.get(k, d))
SEEDS, N, W, F, C, SD = E("SEEDS", 4), E("N", 8000), E("WINDOW", 500), E("F", 8), E("C", 16), E("SD", 0.04)


def with_ref(X, ref, g):
    if not ref:
        return X
    return torch.cat([X, 2.0 + 0.001 * (2 * torch.rand(len(X), 1, generator=g) - 1)], 1)


def draw(cen, n, g):
    y = torch.randint(0, len(cen), (n,), generator=g)
    return (cen[y] + SD * torch.randn(n, cen.shape[1], generator=g)).clamp(0, 1), y


def live(X, seed):
    leaf = PhasecyteLeaf(lambda x: x, X[:W], seed, 0, window=W, class_cap=None,
                         manifold=False, composer=False, verbose=False)
    for i in range(0, len(X), W):
        leaf.observe(X[i:i + W], [None] * len(X[i:i + W]))
    return leaf.mixed


def kmeans(X, k, seed, iters=40, restarts=5):
    """k-means++ start, best of `restarts` by inertia (a single random start
    merged true classes and made a weak control: first s079 run)."""
    g = torch.Generator().manual_seed(seed)
    best, best_in = None, float("inf")
    for _ in range(restarts):
        c = X[torch.randint(0, len(X), (1,), generator=g)].clone()
        while len(c) < k:
            d2 = torch.cdist(X, c).min(1).values ** 2
            c = torch.cat([c, X[torch.multinomial(d2 / d2.sum(), 1, generator=g)]])
        for _ in range(iters):
            a = torch.cdist(X, c).argmin(1)
            for j in range(k):
                if bool((a == j).any()):
                    c[j] = X[a == j].mean(0)
        inertia = float((torch.cdist(X, c).min(1).values ** 2).sum())
        if inertia < best_in:
            best, best_in = c.clone(), inertia
    return best


def naming(assign, y, k, n_true):
    """class -> majority truth of its lived members (-1 = no member)."""
    out = torch.full((k,), -1, dtype=torch.long)
    for j in assign.unique().tolist():
        out[j] = torch.bincount(y[assign == j], minlength=n_true).argmax()
    return out


def auc(pos, neg):
    """P(a positive scores above a negative)."""
    s = torch.cat([pos, neg]).double()
    r = torch.empty(len(s), dtype=torch.double)
    r[s.argsort()] = torch.arange(1, len(s) + 1, dtype=torch.double)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def shares(state):
    return [float((state == s).float().mean()) for s in range(3)]


def main_world(seed, ref):
    g = torch.Generator().manual_seed(100 + seed)
    cen = 0.1 + 0.8 * torch.rand(C, F, generator=g)
    Xl, yl = draw(cen, N, g)
    Xc, yc = draw(cen, 2000, g)
    pa = torch.randint(0, C, (2000,), generator=g)
    pb = (pa + 1 + torch.randint(0, C - 1, (2000,), generator=g)) % C
    Xh = ((cen[pa] + cen[pb]) / 2 + SD * torch.randn(2000, F, generator=g)).clamp(0, 1)
    Xn = torch.rand(2000, F, generator=g)
    Xl, Xc, Xh, Xn = (with_ref(x, ref, g) for x in (Xl, Xc, Xh, Xn))
    m = live(Xl, seed)
    k = len(m.classes)
    name = naming(m.classify(Xl)[0], yl, k, C)
    # bands and looks: V looks = V fresh noisy draws of the same thing
    bands = {}
    for band in ("noise", "spread"):
        for V in (1, 4):
            def looks(center):
                x = (center[:, None, :] + SD * torch.randn(len(center), V, F, generator=g)).clamp(0, 1)
                if ref:
                    x = torch.cat([x, 2.0 + 0.001 * (2 * torch.rand(len(center), V, 1, generator=g) - 1)], 2)
                return x
            a_, b_ = read_moments(m, looks(cen[yc]), band=band), read_moments(m, looks((cen[pa] + cen[pb]) / 2), band=band)
            bands[(band, V)] = (float((a_.state == 2).float().mean()), float((b_.state == 1).float().mean()),
                                       float((name[a_.top] == yc).float().mean()), auc(-b_.gap, -a_.gap))
    rc, rh, rn = (read_moments(m, x, band="noise") for x in (Xc, Xh, Xn))
    out = dict(k=k, clean=shares(rc.state), half=shares(rh.state), noise=shares(rn.state),
               acc=float((name[rc.top] == yc).float().mean()))
    out["bands"] = bands
    out["gapq"] = [float(rc.gap.median()), float(rc.gap.max()), float(rc.margin.median()), float(rh.gap.median()), float(rn.margin.median())]
    t1, t2 = name[rh.top], name[rh.second.clamp(min=0)]
    lo, hi = torch.minimum(pa, pb), torch.maximum(pa, pb)
    out["half_pair"] = float(((torch.minimum(t1, t2) == lo) & (torch.maximum(t1, t2) == hi)).float().mean())
    out["half_one"] = float(((t1 == pa) | (t1 == pb)).float().mean())
    out["auc_gap"] = auc(-rh.gap, -rc.gap)
    out["auc_marg"] = auc(-rn.margin, -rc.margin)
    cb = kmeans(Xl, k, seed)
    kname = naming(torch.cdist(Xl, cb).argmin(1), yl, k, C)
    d = {n_: torch.cdist(x, cb).topk(2, dim=1, largest=False) for n_, x in (("c", Xc), ("h", Xh), ("n", Xn))}
    ratio = lambda t: t.values[:, 0] / t.values[:, 1].clamp_min(1e-9)
    out["k_acc"] = float((kname[d["c"].indices[:, 0]] == yc).float().mean())
    out["k_auc_gap"] = auc(ratio(d["h"]), ratio(d["c"]))
    out["k_auc_marg"] = auc(d["n"].values[:, 0], d["c"].values[:, 0])
    k1, k2 = kname[d["h"].indices[:, 0]], kname[d["h"].indices[:, 1]]
    out["k_half_pair"] = float(((torch.minimum(k1, k2) == lo) & (torch.maximum(k1, k2) == hi)).float().mean())
    return out


def pair_world(seed, ref, kind):
    g = torch.Generator().manual_seed(200 + seed)
    bg = 0.1 + 0.8 * torch.rand(6, F, generator=g)
    base = 0.1 + 0.4 * torch.rand(F, generator=g)
    A, B = base.clone(), base.clone()
    if kind == "largest":
        A[0], B[0] = 0.9, 0.6
    elif kind == "scale":
        A[0] = 0.9; B = 0.6 * A
    else:                       # wrap
        A[0], B[0] = 0.97, 0.02
    cen = torch.cat([bg, A[None], B[None]])
    Xl, yl = draw(cen, N, g)
    Xt, yt = draw(cen[6:], 2000, g)
    yt = yt + 6
    Xl, Xt = with_ref(Xl, ref, g), with_ref(Xt, ref, g)
    m = live(Xl, seed)
    k = len(m.classes)
    name = naming(m.classify(Xl)[0], yl, k, 8)
    hers = float((name[m.classify(Xt)[0]] == yt).float().mean())
    cb = kmeans(Xl, k, seed)
    kname = naming(torch.cdist(Xl, cb).argmin(1), yl, k, 8)
    return k, hers, float((kname[torch.cdist(Xt, cb).argmin(1)] == yt).float().mean())


if __name__ == "__main__":
    t0 = time.time(); BANDS = {}
    print(f"# reading check: {F} columns, {C} true classes, sd {SD}, {N} moments lived, {W} a sitting, seeds 0..{SEEDS - 1}")
    print("# states are shares empty/frustrated/resolved")
    for ref in (1, 0):
        print(f"\n## (i)-(iii) reference column {'ON' if ref else 'OFF'}")
        print("seed | her classes | (i) clean e/f/r | named right: hers, k-means | (ii) halfway e/f/r | top+second are the pair: hers, k-means | top is one of the pair | AUC clean-vs-halfway: her gap, k-means ratio | (iii) noise e/f/r | AUC clean-vs-noise: her margin, k-means d1 | clean gap median, max; clean margin median; halfway gap median; noise margin median")
        for s in range(SEEDS):
            o = main_world(s, ref)
            if ref: BANDS[s] = o["bands"]
            f3 = lambda v: "/".join(f"{x:.2f}" for x in v)
            print(f"{s} | {o['k']} | {f3(o['clean'])} | {o['acc']:.3f}, {o['k_acc']:.3f} | {f3(o['half'])} | {o['half_pair']:.2f}, {o['k_half_pair']:.2f} | {o['half_one']:.2f} | {o['auc_gap']:.3f}, {o['k_auc_gap']:.3f} | {f3(o['noise'])} | {o['auc_marg']:.3f}, {o['k_auc_marg']:.3f} | {', '.join(f'{x:.2f}' for x in o['gapq'])}", flush=True)
    print("\n## bands and looks (reference column ON): clean RESOLVED | halfway FRUSTRATED | clean named right | AUC clean-vs-halfway by gap")
    for s in range(SEEDS):
        for (band, V), v in BANDS[s].items():
            print(f"{s} | {band}, {V} look{'s' if V > 1 else ''} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.3f} | {v[3]:.3f}", flush=True)
    print("\n## (iv) a pair told apart (share of the pair's unseen moments named right; chance .50 if she holds them as one)")
    print("kind | seed | reference ON: classes, hers, k-means | reference OFF: classes, hers, k-means")
    for kind in ("largest", "scale", "wrap"):
        for s in range(SEEDS):
            a, b = pair_world(s, 1, kind), pair_world(s, 0, kind)
            print(f"{kind} | {s} | {a[0]}, {a[1]:.3f}, {a[2]:.3f} | {b[0]}, {b[1]:.3f}, {b[2]:.3f}", flush=True)
    print(f"\n# {time.time() - t0:.0f} s")
