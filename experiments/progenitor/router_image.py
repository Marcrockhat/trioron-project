"""Images — she scans patches and names each, a small conv net decides. The second
trial of docs/design/phasecyte_router.md (draft: docs/design/router_drafts/image_s078.md;
Rocky s079: "Yes to all, go ahead."). A toy phasecyte leaf; no organism is involved.

Fashion-MNIST 28x28. Scan: 7x7 patches, step 3 -> 8x8 = 64 patches per image, row by
row. One moment of hers = 49 pixels + a reference column 2.0 (jitter .001). She lives
the patches of HER images with NO labels, a sitting every 1,000 patches. Then she is
only read (no deposit): class + top-two reading (spread band) per patch.

PART A, all ten garments. The same net, images and budget for every arm:
  1 hers, class only          2 hers, class + top-two reading
  3 k-means (k = her classes, fitted on her patches), index
  4 the same k-means, two nearest centres blended by distance
  5 k random patches as the codebook      6 no codebook: learned 7x7 step-3 layer on pixels
  7 her tokens as a bag (counts, a linear layer)
PART B, the open part. Another leaf lives 8 garments (no trouser, no bag); the decider
is trained on those 8. Then ARR images of all ten go through her and she lives them.
Read: classes born; states of the new garments' patches before / after; old tokens held
(the same class, or a child of it); the decider with a child's row copied from its
parent and ONLY new rows + last layer trained on LAB labelled images.
Controls: k-means kept as it was (last layer trained on the same LAB images); k-means
refitted on everything (held = the new centre's nearest old centre is the old token;
decider trained again in full).

Run from repo root:  python3 experiments/progenitor/router_image.py
Env: SEEDS=4 HER=3000 DEC=20000 TEST=10000 ARR=1000 LAB=500 EPOCHS=15 CAP=256 PARTS=AB
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
sys.path.insert(0, os.getcwd())
from trioron.pcll import PhasecyteLeaf, read_moments
from trioron.pcll.reading import STATE_NAMES

E = lambda k, d: type(d)(os.environ.get(k, d))
SEEDS, HER, DEC, TEST = E("SEEDS", 4), E("HER", 3000), E("DEC", 20000), E("TEST", 10000)
ARR, LAB, EPOCHS, CAP, PARTS = E("ARR", 1000), E("LAB", 500), E("EPOCHS", 15), E("CAP", 256), E("PARTS", "AB")
SIT, EMB, NEW = 1000, 8, (1, 8)                       # trouser, bag
RAW = "outputs/data/FashionMNIST/raw/"


def load(stem):
    x = np.frombuffer(open(RAW + stem + "-images-idx3-ubyte", "rb").read(), np.uint8, offset=16)
    y = np.frombuffer(open(RAW + stem + "-labels-idx1-ubyte", "rb").read(), np.uint8, offset=8)
    return torch.tensor(x.reshape(-1, 28, 28).copy()).float() / 255, torch.tensor(y.copy()).long()


def scan(img):
    """[N, 28, 28] -> [N, 64, 49], patches row by row."""
    return Fn.unfold(img[:, None], 7, stride=3).transpose(1, 2).contiguous()


def with_ref(P, g):
    return torch.cat([P, 2.0 + 0.001 * (2 * torch.rand(len(P), 1, generator=g) - 1)], 1)


# ── her ──────────────────────────────────────────────────────────────────
class Her:
    def __init__(self, img, seed):
        self.g = torch.Generator().manual_seed(77 + seed)
        self.ids, self.counts, self.t = {}, [], 0.0
        X = with_ref(scan(img[:160]).reshape(-1, 49), self.g)
        self.leaf = PhasecyteLeaf(lambda x: x, X, seed, 0, window=SIT, class_cap=CAP,
                                  manifold=True, composer=False, verbose=False)
        self.m = self.leaf.mixed

    def live(self, img):
        t0 = time.time()
        X = with_ref(scan(img).reshape(-1, 49), self.g)
        for i in range(0, len(X), SIT):
            self.leaf.observe(X[i:i + SIT], [None] * len(X[i:i + SIT]))
            self.counts.append(len(self.m.classes))
        self.t += time.time() - t0

    def read(self, img):
        """Per patch: token id (stable over her growth), second id, blend weight of
        the top, margin / 10, state. All [N, 64]."""
        for c in self.m.classes:
            self.ids.setdefault(c.name, len(self.ids))
        idx = torch.tensor([self.ids[c.name] for c in self.m.classes])
        out = [[], [], [], [], []]
        for i in range(0, len(img), 256):
            r = read_moments(self.m, with_ref(scan(img[i:i + 256]).reshape(-1, 49), self.g))
            b = torch.where(r.second >= 0, r.second, r.top)
            w = (0.5 + r.gap.clamp(0, 3) / 6).float()
            for o, v in zip(out, (idx[r.top], idx[b], w, (r.margin / 10).float(), r.state)):
                o.append(v.reshape(-1, 64))
        return [torch.cat(o) for o in out]

    def roots(self, n_before):
        """token id -> the id (< n_before) that is it or its ancestor, else -1."""
        name_of = {nid: nm for nm, nid in self.m._node.items()}
        root = torch.full((len(self.ids),), -1, dtype=torch.long)
        for nm, k in self.ids.items():
            nid = self.m._node.get(nm)
            while nid is not None:
                j = self.ids.get(name_of[nid], len(self.ids))
                if j < n_before:
                    root[k] = j; break
                nid = self.m._parent_node.get(nid)
        return root


# ── codebooks ────────────────────────────────────────────────────────────
def kmeans(X, k, seed, iters=30, restarts=3):
    g = torch.Generator().manual_seed(seed)
    best, best_in = None, float("inf")
    for _ in range(restarts):
        c = X[torch.randint(0, len(X), (1,), generator=g)].clone()
        d2 = torch.cdist(X, c).squeeze(1) ** 2
        while len(c) < k:
            c = torch.cat([c, X[torch.multinomial(d2 / d2.sum(), 1, generator=g)]])
            d2 = torch.minimum(d2, torch.cdist(X, c[-1:]).squeeze(1) ** 2)
        for _ in range(iters):
            a = torch.cdist(X, c).argmin(1)
            s = torch.zeros_like(c).index_add_(0, a, X)
            n = torch.bincount(a, minlength=k).float()
            c = torch.where(n[:, None] > 0, s / n[:, None].clamp_min(1), c)
        inertia = float((torch.cdist(X, c).min(1).values ** 2).sum())
        if inertia < best_in:
            best, best_in = c.clone(), inertia
    return best


def code(img, cen):
    """Nearest and second centre, the top's blend weight, d1. All [N, 64]."""
    out = [[], [], [], []]
    for i in range(0, len(img), 1000):
        d, j = torch.cdist(scan(img[i:i + 1000]).reshape(-1, 49), cen).topk(min(2, len(cen)), largest=False)
        w = d[:, -1] / (d[:, 0] + d[:, -1]).clamp_min(1e-9)
        for o, v in zip(out, (j[:, 0], j[:, -1], w, d[:, 0] / 3)):
            o.append(v.reshape(-1, 64))
    return [torch.cat(o) for o in out]


# ── the decider ──────────────────────────────────────────────────────────
class Net(nn.Module):
    """front: 'tok' (embedding of the class), 'blend' (two embeddings + one channel),
    'pix' (a learned 7x7 step-3 layer), 'bag' (counts, linear)."""
    def __init__(self, front, n_tok=0):
        super().__init__()
        self.front, self.n = front, n_tok
        if front in ("tok", "blend"): self.emb = nn.Embedding(n_tok, EMB)
        if front == "pix": self.first = nn.Conv2d(1, EMB, 7, stride=3)
        if front == "bag": self.lin = nn.Linear(n_tok, 10); return
        self.c1 = nn.Conv2d(EMB + (front == "blend"), 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.lin = nn.Linear(32, 10)

    def forward(self, x):
        if self.front == "bag":
            return self.lin(Fn.one_hot(x[0], self.n).float().sum(1) / 64)
        if self.front == "pix":
            h = self.first(x[0][:, None])
        else:
            h = self.emb(x[0])
            if self.front == "blend":
                w = x[2][..., None]
                h = torch.cat([w * h + (1 - w) * self.emb(x[1]), x[3][..., None]], -1)
            h = h.reshape(-1, 8, 8, h.shape[-1]).permute(0, 3, 1, 2)
        h = Fn.max_pool2d(torch.relu(self.c1(h)), 2)
        return self.lin(torch.relu(self.c2(h)).mean((2, 3)))


def fit(net, x, y, seed, epochs=EPOCHS, batch=128, only=None, new_rows=None):
    """Adam, a fixed budget. only = parameter names trained; new_rows = embedding rows
    that may move (the others get no gradient)."""
    g = torch.Generator().manual_seed(seed)
    for n, p in net.named_parameters():
        p.requires_grad_(only is None or any(n.startswith(o) for o in only))
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=2e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(y), generator=g).split(batch):
            opt.zero_grad()
            Fn.cross_entropy(net([t[idx] for t in x]), y[idx]).backward()
            if new_rows is not None:
                net.emb.weight.grad[~new_rows] = 0
            opt.step()
    return net


@torch.no_grad()
def acc(net, x, y, mask=None):
    p = torch.cat([net([t[i:i + 2000] for t in x]).argmax(1) for i in range(0, len(y), 2000)])
    ok = (p == y).float()
    return float(ok.mean() if mask is None else ok[mask].mean())


def make(front, n_tok, seed):
    torch.manual_seed(seed)
    return Net(front, n_tok)


def states(st, ink=None):
    s = st.flatten() if ink is None else st.flatten()[ink.flatten()]
    return " ".join(f"{STATE_NAMES[k]} {float((s == k).float().mean()):.2f}" for k in (2, 1, 0))


def grew(counts):
    q = [counts[min(len(counts) - 1, int(len(counts) * f) - 1)] for f in (.25, .5, .75, 1)]
    last = len(counts) - 1 - max(i for i, c in enumerate(counts) if i == 0 or c != counts[i - 1])
    return f"{counts[-1]} (at quarter marks {q}; same count for the last {last} sittings; " + \
           ("AT THE CAP" if counts[-1] >= CAP - 1 else "under the cap") + ")"


# ── part A ───────────────────────────────────────────────────────────────
def part_a(seed, tr, ytr, te, yte, perm):
    i_her, i_dec = perm[:HER], perm[HER:HER + DEC]
    her = Her(tr[i_her], seed); her.live(tr[i_her])
    t0 = time.time()
    xd, xt = her.read(tr[i_dec]), her.read(te)
    t_read = time.time() - t0
    k, yd = len(her.ids), ytr[i_dec]
    P = scan(tr[i_her]).reshape(-1, 49)
    cen = kmeans(P, k, seed)
    g = torch.Generator().manual_seed(seed)
    rnd = P[torch.randperm(len(P), generator=g)[:k]]
    kd, kt, rd, rt = code(tr[i_dec], cen), code(te, cen), code(tr[i_dec], rnd), code(te, rnd)
    arms = [("1 hers class", "tok", xd, xt), ("2 hers class+top-two", "blend", xd, xt),
            ("3 k-means", "tok", kd, kt), ("4 k-means blended", "blend", kd, kt),
            ("5 random patches", "tok", rd, rt), ("6 pixels, learned layer", "pix", [tr[i_dec]], [te]),
            ("7 hers, bag", "bag", xd, xt)]
    res = {n: acc(fit(make(f, k, seed), a, yd, seed), b, yte) for n, f, a, b in arms}
    ink = scan(te).sum(-1) > 0
    sh = torch.zeros_like(te[:1000]); sh[:, :, 1:] = te[:1000, :, :-1]
    shift_her = float((her.read(sh)[0] != xt[0][:1000]).float().mean())
    shift_km = float((code(sh, cen)[0] != kt[0][:1000]).float().mean())
    print(f"A | seed {seed} | " + " | ".join(f"{n} {v:.4f}" for n, v in res.items()), flush=True)
    print(f"    her classes {grew(her.counts)}; test patches: all {states(xt[4])}; with ink {states(xt[4], ink)}", flush=True)
    print(f"    token changes when the image moves 1 pixel: hers {shift_her:.3f}, k-means {shift_km:.3f}; "
          f"her life {her.t:.0f} s, reading {t_read:.0f} s", flush=True)
    return res


# ── part B ───────────────────────────────────────────────────────────────
def part_b(seed, tr, ytr, te, yte, perm):
    old_tr = ~torch.isin(ytr, torch.tensor(NEW))
    i_dec = perm[HER:HER + DEC]
    rest = perm[HER + DEC:]
    i_arr, rest = rest[:ARR], rest[ARR:]              # all ten, as they come
    i_her = rest[old_tr[rest]][:HER]                  # eight garments only
    i_lab = i_arr[:LAB]
    d8 = i_dec[old_tr[i_dec]]
    old_te = ~torch.isin(yte, torch.tensor(NEW))
    ink = scan(te).sum(-1) > 0

    her = Her(tr[i_her], seed); her.live(tr[i_her])
    x8, xt0 = her.read(tr[d8]), her.read(te)
    n0 = len(her.ids)
    net = fit(make("tok", n0, seed), x8, ytr[d8], seed)
    base = acc(net, xt0, yte, old_te)
    her.live(tr[i_arr])
    xt1, xl = her.read(te), her.read(tr[i_lab])
    n1, root = len(her.ids), her.roots(n0)
    live = len(her.m.classes)
    held = float((root[xt1[0]] == xt0[0])[old_te].float().mean())
    grown = make("tok", n1, seed); grown.load_state_dict({**net.state_dict(), "emb.weight": torch.cat(
        [net.emb.weight.data, torch.where(root[n0:, None] >= 0, net.emb.weight.data[root[n0:].clamp_min(0)],
                                          net.emb.weight.data.mean(0, keepdim=True))])})
    untouched = acc(grown, xt1, yte, old_te)
    new_rows = torch.arange(n1) >= n0
    fit(grown, xl, ytr[i_lab], seed, epochs=30, batch=50, only=("emb", "lin"), new_rows=new_rows)
    h_old, h_new = acc(grown, xt1, yte, old_te), acc(grown, xt1, yte, ~old_te)

    P0 = scan(tr[i_her]).reshape(-1, 49)
    cen = kmeans(P0, n0, seed)
    k8, kt = code(tr[d8], cen), code(te, cen)
    knet = fit(make("tok", n0, seed), k8, ytr[d8], seed)
    k_base = acc(knet, kt, yte, old_te)
    fit(knet, code(tr[i_lab], cen), ytr[i_lab], seed, epochs=30, batch=50, only=("lin",))
    k_old, k_new = acc(knet, kt, yte, old_te), acc(knet, kt, yte, ~old_te)
    cen2 = kmeans(torch.cat([P0, scan(tr[i_arr]).reshape(-1, 49)]), live, seed)
    kt2 = code(te, cen2)
    near = torch.cdist(cen2, cen).argmin(1)
    r_held = float((near[kt2[0]] == kt[0])[old_te].float().mean())
    rnet = fit(make("tok", live, seed), code(tr[i_dec], cen2), ytr[i_dec], seed)
    r_old, r_new = acc(rnet, kt2, yte, old_te), acc(rnet, kt2, yte, ~old_te)

    nw = (~old_te)[:, None] & ink; od = old_te[:, None] & ink
    print(f"B | seed {seed} | her classes before {n0}, born after the new garments {n1 - n0}, live {live}; {grew(her.counts)}", flush=True)
    print(f"    inked patches of the NEW garments: before {states(xt0[4], nw)}; after {states(xt1[4], nw)}", flush=True)
    print(f"    inked patches of the old garments: before {states(xt0[4], od)}; after {states(xt1[4], od)}", flush=True)
    print(f"    old tokens held: hers {held:.3f}; k-means refitted {r_held:.3f} (kept: 1 by construction)", flush=True)
    print(f"    decider, old eight / new two: hers before growth {base:.4f} / -; grown, nothing trained {untouched:.4f} / -; "
          f"new rows + last layer on {LAB} images {h_old:.4f} / {h_new:.4f}", flush=True)
    print(f"    k-means kept: before {k_base:.4f} / -; last layer on {LAB} images {k_old:.4f} / {k_new:.4f}; "
          f"k-means refitted, decider trained in full {r_old:.4f} / {r_new:.4f}", flush=True)
    return dict(held=held, r_held=r_held, h_new=h_new, k_new=k_new)


if __name__ == "__main__":
    t0 = time.time()
    tr, ytr = load("train"); te, yte = load("t10k"); te, yte = te[:TEST], yte[:TEST]
    print(f"# images by patch scan: Fashion-MNIST, her stream {HER} images, decider {DEC}, test {len(te)}, cap {CAP}, epochs {EPOCHS}, seeds 0..{SEEDS - 1}")
    A, B = [], []
    for s in range(SEEDS):
        perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(500 + s))
        if "A" in PARTS: A.append(part_a(s, tr, ytr, te, yte, perm))
        if "B" in PARTS: B.append(part_b(s, tr, ytr, te, yte, perm))
        print(f"# seed {s} done at {time.time() - t0:.0f} s", flush=True)
    if A:
        print("# mean over seeds: " + " | ".join(f"{n} {sum(a[n] for a in A) / len(A):.4f}" for n in A[0]))
        a1, a2, a3 = (list(A[0])[i] for i in (0, 1, 2))
        print(f"# G1 (arm 1 not more than .02 under arm 3, every seed): {'PASS' if all(a[a1] >= a[a3] - .02 for a in A) else 'NOT PASSED'}")
        print(f"# G2 (arm 2 above arm 1, every seed): {'PASS' if all(a[a2] > a[a1] for a in A) else 'NOT PASSED'}")
    if B:
        ok = all(b["held"] > b["r_held"] and b["h_new"] > b["k_new"] for b in B)
        print(f"# G3 (old tokens held above refitted k-means AND new two above k-means kept, every seed): {'PASS' if ok else 'NOT PASSED'}")
    print(f"# {time.time() - t0:.0f} s")
