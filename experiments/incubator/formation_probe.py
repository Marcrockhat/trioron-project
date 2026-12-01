"""What do her classes look like against a stated expectation?  Read-only, on a saved home.

Rocky s075: "what is the expected class formation?" ... "a class is something that direct a
correct response?"  The old gates ask whether a hidden state can be READ from her classes;
they never ask how the classes are formed.  This reads one home's saved body against the
formation rows of Chloe's draft (nothing here is a gate; nothing is signed):
  count       classes held, and whether the count still rises at the end of her fetal days
  use         how many classes the moments she lived fall in (no learning), moments a class
  same state  of pairs of UNSEEN moments in the same state of her world, the share she puts
              in one class; and of pairs in different states.  Control: a k-means with as
              many classes as there are states (fitted on her lived moments, same numbers).
The states: body sense = (busy, full, elsewhere, window), and the same with what she holds,
her marks and night added; sense of change = (the kick, which hidden state switched);
ear = silence or text.  Nothing is saved, nothing is lived.

    VEE_HOME=outputs/incubator/<home> python3 experiments/incubator/formation_probe.py
"""
from __future__ import annotations
import os, sys
import torch
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(__file__))
import vee_body as vb
import fetal as F
from germline_checks import kmeans
from world import HIDDEN, PER_DAY

J = {h: i for i, h in enumerate(HIDDEN)}


def code(cols: list[torch.Tensor]) -> torch.Tensor:
    """One integer per moment from several small integer columns."""
    out = torch.zeros(len(cols[0]), dtype=torch.long)
    for c in cols:
        c = c.long() - c.long().min()
        out = out * (int(c.max()) + 1) + c
    return out


def together(cls: torch.Tensor, state: torch.Tensor) -> tuple[float, float]:
    """(share of same-state pairs in one class, share of different-state pairs in one class)."""
    n = len(cls)
    up = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
    t, s = (cls[:, None] == cls[None])[up], (state[:, None] == state[None])[up]
    return t[s].float().mean().item(), t[~s].float().mean().item()


if __name__ == "__main__":
    body = vb.Body.load()
    ex = body.extra
    F.own_channel(body); F.CORRIDOR = getattr(ex["world"], "corridor", 0.0)
    log = torch.load(F.LOG, weights_only=False)
    X, Hd, T, A = (torch.cat(log[k]) for k in ("X", "hidden", "text", "action"))
    Xp, Hp, Tp, Ap = F.probe(vb.language_sense()(vb.wiki_states()), body.seed)
    name = os.path.basename(os.path.normpath(vb.HOME))
    print(f"# formation, {name}: seed {body.seed}, {ex['day']} days old ({ex['fetal_day']} fetal), {body.moments} moments lived; "
          f"blur {'yes' if body.blur is not None else 'no'}; corridor {F.CORRIDOR}; random channel {F.NOISE_CH}; read-only; one organism, one seed")

    hist = log["classes"]
    print("\n  count (classes held at the end of a fetal day)")
    marks = sorted({max(len(hist) - d, 1) for d in (60, 30, 20, 10, 0)})
    for k in body.organs():
        row = "  ".join(f"day {d}: {hist[d - 1].get(k, 0)}" for d in marks)
        last = (hist[-1].get(k, 0) - hist[-11].get(k, 0)) / 10 if len(hist) > 10 else float("nan")
        print(f"    {k:5} {row}   | new a day over the last 10 days: {last:.1f}")

    def switch(H):
        d = torch.zeros(len(H), dtype=torch.long)
        for h in ("busy", "full", "elsewhere", "window"):
            d[1:] = d[1:] * 2 + (H[1:, J[h]] != H[:-1, J[h]]).long()
        return d
    hold = lambda M: ((M[:, 106] + 1) * 2).round()
    mark = lambda M: ((M[:, 107] + 1) * 4).round()
    four = lambda H: [H[:, J[h]] for h in ("busy", "full", "elsewhere", "window")]
    states = {
        "soma": [("busy, full, elsewhere, window", code(four(Hd)), code(four(Hp))),
                 ("the same + holds, marks, night", code(four(Hd) + [hold(X), mark(X), Hd[:, J["night"]]]), code(four(Hp) + [hold(Xp), mark(Xp), Hp[:, J["night"]]]))],
        "kin": [("the kick, which state switched", code([A, switch(Hd)]), code([Ap, switch(Hp)]))],
        "ear": [("silence or text", (T >= 0).long(), (Tp >= 0).long())],
    }
    for k, leaf in body.organs().items():
        m = leaf.mixed
        P, Pp = (vb.changes(M) if k == "kin" else body.part(k, M) for M in (X, Xp))
        S, Sp = body.seen(k, P), body.seen(k, Pp)
        cls, clsp = m.classify(S)[0], m.classify(Sp)[0]
        held, n = len(m.classes), len(cls)
        cnt = torch.bincount(cls[cls >= 0], minlength=held)
        recent = cls[-10 * PER_DAY:]
        print(f"\n  {k}: {held} classes held")
        print(f"    use: her {n} fetal moments fall in {int((cnt > 0).sum())} classes ({(cnt > 0).float().mean():.2f} of those held); "
              f"her last 10 days in {recent.unique().numel()}; {n / held:.1f} moments a class; "
              f"classes with 1 or 2 of these moments {int(((cnt > 0) & (cnt <= 2)).sum())}, with none {int((cnt == 0).sum())}")
        print(f"    the {len(Xp)} unseen moments fall in {clsp.unique().numel()} classes")
        for what, st, stp in states[k]:
            ns = st.unique().numel()
            C = kmeans(S, max(ns, 2), body.seed)
            a, b = together(clsp, stp)
            ca, cb = together(torch.cdist(Sp, C).argmin(1), stp)
            print(f"    same state [{what}]: {ns} states lived, {stp.unique().numel()} among the unseen | pairs in one class: "
                  f"same state hers {a:.2f} (k-means of {max(ns, 2)}: {ca:.2f}); different state hers {b:.3f} (k-means {cb:.3f})")
        if k == "ear":
            txt = Tp >= 0
            up = torch.triu(torch.ones(len(Tp), len(Tp), dtype=torch.bool), 1)
            t = (clsp[:, None] == clsp[None])[up]
            ss, tt = (~txt[:, None] & ~txt[None])[up], (txt[:, None] & txt[None] & (Tp[:, None] != Tp[None]))[up]
            print(f"    pairs in one class: two silent moments {t[ss].float().mean():.2f}; two different sentences {t[tt].float().mean():.2f}; "
                  f"silence takes {clsp[~txt].unique().numel()} classes, text {clsp[txt].unique().numel()}")
