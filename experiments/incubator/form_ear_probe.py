"""A toy ear that hears the written FORM of a wording, not a language model's meaning.

Rocky s073: "we feed it using QWEN, an LLM ... Language model I think is not compatible with
her native environment until being born."  The question before any organism is designed
around it: can a phasecyte leaf learn, from the matron's replies alone, that differently
written wordings ask the same thing?  Until now Qwen placed rewordings close together for her.

Two toy leaves per seed, the same life, the same wordings, no organism touched:
  qwen   the ear as hers: Qwen's state through the fixed language sense (64 numbers)
  form   letter patterns: the wording's letter triples, hashed and folded to 64 numbers by a
         fixed random map (no model, nothing learned)
Each sees its numbers blurred in 2 steps, as her ear does.  Life: PRE days unaddressed (text
going by and silence), then DAYS days with 24 exchanges a day (18 on the six things, 6 on
what is not taught), labels to the leaf as in birth.py; all six things from the first day.
Read: the gate's 46 wordings never heard.  Controls on each arm's own sharp numbers: the mean
of what was taught per reply (cosine), and the nearest taught wording.

    python3 experiments/incubator/form_ear_probe.py        Env: SEEDS=3 PRE=10 DAYS=30
"""
from __future__ import annotations
import json, os, sys, zlib
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MATERIAL", "_rich")
import vee_body as vb
import birth as B
from trioron.pcll import PhasecyteLeaf
from trioron.organs.blur import Blur
from trioron.organs.layout import can_be_silent

E = lambda k, d: type(d)(os.environ.get(k, d))
SEEDS, PRE, DAYS, BUCKETS = E("SEEDS", 3), E("PRE", 10), E("DAYS", 30), 4096
PER_DAY, EX, U = 96, 24, len(B.ORDER)


def form(texts: list[str]) -> torch.Tensor:
    """Letter triples of each wording (lower case, words fenced by spaces) -> 64 numbers."""
    C = torch.zeros(len(texts), BUCKETS)
    for r, t in enumerate(texts):
        s = " " + " ".join(t.lower().split()) + " "
        for i in range(len(s) - 2):
            C[r, zlib.crc32(s[i:i + 3].encode()) % BUCKETS] += 1
    M = torch.randn(BUCKETS, vb.LANG, generator=torch.Generator().manual_seed(77))
    return Fn.normalize(Fn.normalize(C, dim=1) @ M, dim=1)


def life(S, A, lab, held, seed):
    """One toy leaf's life on numbers S (wordings) and A (text going by).  Returns its replies to the held wordings."""
    g = np.random.default_rng(seed)
    amb = lambda n: torch.stack([A[int(g.integers(len(A)))] if g.random() < 0.5 else torch.zeros(vb.LANG) for _ in range(n)])
    pool = amb(10 * vb.WINDOW)
    leaf = PhasecyteLeaf(lambda x: x, pool, seed, 0, window=vb.WINDOW, class_cap=None, manifold=True, composer=True, verbose=False)
    blur = Blur(pool, none=can_be_silent("ear"))
    def sit(X, labels=None):
        leaf.mixed.observe(blur.see(X), labels=labels); leaf.sub.end_task()
    for _ in range(PRE * PER_DAY // vb.WINDOW): sit(amb(vb.WINDOW))
    order = {f: [int(i) for i in g.permutation(((lab == f) & ~held).nonzero().squeeze(1).numpy())] for f in range(U + 1)}
    at = {f: 0 for f in order}
    for _ in range(DAYS):
        X, labels = amb(PER_DAY), [None] * PER_DAY
        today = []
        for f in range(U + 1):
            for _ in range(3 if f < U else EX - 3 * U):
                today.append(order[f][at[f] % len(order[f])]); at[f] += 1
        for m, i in zip(np.sort(g.choice(PER_DAY, EX, replace=False)), g.permutation(today)):
            X[m] = S[i]; labels[m] = f"g{int(lab[i])}"
        for s in range(0, PER_DAY, vb.WINDOW): sit(X[s:s + vb.WINDOW], labels[s:s + vb.WINDOW])
    def say(Q):
        names = leaf.member_names()
        return torch.tensor([int(names[c]) if c >= 0 else -1 for c in leaf.mixed.classify(blur.see(Q))[0].tolist()])
    return say(S[held]), say(S[~held]), len(leaf.mixed.classes)


if __name__ == "__main__":
    texts, Sq, lab, held, _ = B.material("Xofie")
    wiki = [json.loads(l)["text"] for l in open(f"{vb.OUT}/wiki_sent.jsonl")]
    Aq = vb.language_sense()(vb.wiki_states())
    F = form(texts + wiki)
    Sf, Af = F[:len(texts)] * Sq.norm(dim=1).mean(), F[len(texts):] * Aq.norm(dim=1).mean()
    want, fact = lab[held], lab[held] < U
    print(f"# form-ear probe: {int((~held).sum())} wordings taught, {int(held.sum())} never heard ({int(fact.sum())} on the six things, "
          f"{int((~fact).sum())} not taught); {PRE} days unaddressed, {DAYS} days of exchanges; {SEEDS} seeds; toy leaves, no organism")
    for name, S, A in (("qwen", Sq, Aq), ("form", Sf, Af)):
        n = Fn.normalize(S, dim=1)
        ids = lab[~held].unique()
        mu = torch.stack([S[~held][lab[~held] == i].mean(0) for i in ids])
        ctl = ids[(n[held] @ Fn.normalize(mu, dim=1).T).argmax(1)]
        nn_ = lab[~held][(n[held] @ n[~held].T).argmax(1)]
        same = (n[~held] @ n[~held].T)
        L = lab[~held]
        within = same[(L[:, None] == L[None]) & (L[:, None] < U) & ~torch.eye(len(L), dtype=torch.bool)].mean().item()
        across = same[(L[:, None] != L[None])].mean().item()
        print(f"\n{name}: cosine between wordings of one thing {within:.2f}, of different things {across:.2f}")
        print(f"  controls on the sharp numbers: class mean  unheard {(ctl == want)[fact].float().mean():.2f}  untaught {(ctl == U)[~fact].float().mean():.2f}"
              f"   | nearest taught wording  unheard {(nn_ == want)[fact].float().mean():.2f}  untaught {(nn_ == U)[~fact].float().mean():.2f}", flush=True)
        rows = []
        for seed in range(SEEDS):
            she, heard, ncls = life(S, A, lab, held, seed)
            r = ((she == want)[fact].float().mean().item(), ((she == U) | (she == -1))[~fact].float().mean().item(),
                 (heard == lab[~held])[lab[~held] < U].float().mean().item(), (she[fact] == -1).float().mean().item())
            rows.append(r)
            print(f"  seed {seed}: unheard {r[0]:.2f}  untaught {r[1]:.2f}  wordings she was taught {r[2]:.2f}  silent on unheard {r[3]:.2f}  classes {ncls}", flush=True)
        m = np.array(rows).mean(0)
        print(f"  mean of {SEEDS}: unheard {m[0]:.2f}  untaught {m[1]:.2f}  taught {m[2]:.2f}")
