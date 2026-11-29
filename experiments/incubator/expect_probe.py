"""A toy leaf of expectation (plan §19): can a phasecyte leaf, labelled by the WORLD with what
followed each moment, tell unease a few moments ahead?  No organism is touched; the
``xofie70_ease`` copy's saved body and log are only read.

Rocky s073: "We need to build it first isn't? ... Without it, there will be no consequences."
A phasecyte sees neither backwards nor forwards (spec §10.1).  The proposal: a leaf lives her
moments, each carrying as its label what came H moments after (uneasy / eased / neither); the
label a class's present members hold is then what usually follows a moment of that kind.

Lived: the copy's fetal days 71-100 (unease on), the numbers her body sense reads (84).
Unseen: 5 days of another run of her world (the fetal gate's probe days, unease on).
Readers, each asked "strongly uneasy (> .5) H moments from now?":
  leaf     a fresh toy leaf, seen through the copy's body-sense blur as it stands at day 100;
           one life per horizon (labels steer a leaf's grouping, so lives cannot be shared)
  hers     the copy's own body sense as saved, each class voting what followed its lived moments
  k-means  the control: as many groups as the leaf has classes, on the sharp numbers, same vote
           (and once more not shown the random channel, reported)
  same     plain: it will be as it is now
  base     the more common answer
Printed per reader: right; strongly uneasy moments ahead found; of those, the ones found when
she is not strongly uneasy now; and when she feels nothing at all now (with false alarms there).

    python3 experiments/incubator/expect_probe.py        Env: SEEDS=3 HORIZONS=1,2,4,8 LOOK=1

``act`` (s074, after the first reading: her world's unease starts on a switch nothing announces,
so there is nothing to foresee in it; what does have a consequence is her own act).  The leaf
reads the present moment WITH the act she is about to make (the echo flags of the next moment)
and the world labels it with what that brought one moment later: eased (unease fell by more
than STEP), tighter (rose by more), neither.  Read on the unseen moments in which she feels
something: is the label right for the act she really made, and, asked about each act in turn
at the same moment, which act does she expect to ease her?

    python3 experiments/incubator/expect_probe.py act
"""
from __future__ import annotations
import copy, os, sys
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("VEE_HOME", "outputs/incubator/copies/xofie70_ease")
os.environ["UNEASE"] = "1"
import vee_body as vb
import fetal as F
from germline_checks import kmeans
from trioron.pcll import PhasecyteLeaf

SEEDS = int(os.environ.get("SEEDS", 3))
HORIZONS = [int(h) for h in os.environ.get("HORIZONS", "1,2,4,8").split(",")]
STRONG, DAYS_ON = 0.5, 30
NEITHER, UNEASY, EASED = 0, 1, 2
LOOK = int(os.environ.get("LOOK", 1))           # act mode: moments after the act over which the world's label is taken
STEP, ECHO = 0.1, slice(100 - 64, 106 - 64)      # act mode: a change of unease that counts; the echo flags inside the body sense's numbers


def followed(u: torch.Tensor, h: int) -> torch.Tensor:
    """What the world shows h moments after each moment (the last h have no answer: -1)."""
    now, then = u[:-h] > STRONG, u[h:] > STRONG
    y = torch.where(then, UNEASY, torch.where(now, EASED, NEITHER))
    return torch.cat([y, torch.full((h,), -1)])


def vote(cls, y, cls_te):
    """Each group says what most often followed its lived moments; elsewhere the common answer."""
    k = y >= 0
    pred = torch.full((len(cls_te),), int(torch.bincount(y[k], minlength=3).argmax()))
    for c in cls[k].unique():
        pred[cls_te == c] = int(torch.bincount(y[k][cls[k] == c], minlength=3).argmax())
    return pred


def row(name, pred, yp, un):
    """right | uneasy ones found | coming unease found where she is not strongly uneasy now | where she feels nothing now: found, false alarms"""
    k = yp >= 0
    hit, want, e, z = (pred == UNEASY)[k], (yp == UNEASY)[k], (un <= STRONG)[k], (un == 0)[k]
    f = lambda m: m.float().mean().item() if len(m) else float("nan")
    print(f"    {name:34} right {f(hit == want):.2f}  uneasy found {f(hit[want]):.2f} | not strongly uneasy now: found {f(hit[want & e]):.2f} of {int((want & e).sum())}"
          f" | feeling nothing now: found {f(hit[want & z]):.2f} of {int((want & z).sum())}, false alarms {f(hit[~want & z]):.2f}", flush=True)
    return f(hit == want), f(hit[want]), f(hit[want & e]), f(hit[want & z])


def leaf_life(P, Pp, y, pool, blur, seed):
    """A fresh leaf lives the moments with the world's labels; returns what it expects at the unseen ones."""
    leaf = PhasecyteLeaf(lambda x: x, pool, seed, 3, window=vb.WINDOW, class_cap=None, manifold=True, composer=True, verbose=False)
    labels = [f"g{int(v)}" if v >= 0 else None for v in y]
    for s in range(0, len(P), vb.WINDOW):
        leaf.mixed.observe(blur.see(P[s:s + vb.WINDOW]), labels=labels[s:s + vb.WINDOW]); leaf.sub.end_task()
    names = leaf.member_names()
    cls = leaf.mixed.classify(blur.see(Pp))[0]
    pred = torch.tensor([int(names[c]) if c >= 0 else -1 for c in cls.tolist()])
    pred[pred < 0] = int(torch.bincount(y[y >= 0], minlength=3).argmax())     # a class holding nothing: the common answer
    return pred, len(leaf.mixed.classes)


def with_act(P, acts):
    """The present moment with the echo flags of a given act (one per moment, or one for all)."""
    Q = P.clone()
    Q[:, ECHO] = -1.0
    Q[torch.arange(len(Q)), ECHO.start + torch.as_tensor(acts).expand(len(Q))] = 1.0
    return Q


def act_mode(body, P, Pp, u, up, A, Ap, pool, blur):
    from world import ACTIONS
    def after(u):                                   # what the next LOOK moments brought (their mean against now)
        d = u.unfold(0, LOOK, 1)[1:].mean(1) - u[:-LOOK]
        return torch.where(d < -STEP, EASED, torch.where(d > STEP, UNEASY, NEITHER))
    y, yp = after(u), after(up)
    n, m = len(y), len(yp)
    Q, Qp, Pp, A, u = with_act(P[:n], A[1:n + 1]), with_act(Pp[:m], Ap[1:m + 1]), Pp[:m + 1], A[:n + 1], u[:n + 1]
    felt = up[:m] > 0
    print(f"# label: mean unease over the next {LOOK} moment(s) against now")
    g = torch.Generator().manual_seed(11)
    pool = with_act(pool, torch.randint(0, 6, (len(pool),), generator=g))       # the echo is alive at this leaf's genesis
    pool[:, ECHO.stop] = torch.randint(0, 5, (len(pool),), generator=g) / 2.0 - 1  # and what she holds
    print(f"# act mode: {len(Q)} lived moments, {len(Qp)} unseen ({int(felt.sum())} in which she feels something); eased = unease fell by more than {STEP}; "
          f"after the act she made, unseen and feeling something: eased {(yp[felt] == EASED).float().mean():.2f}, tighter {(yp[felt] == UNEASY).float().mean():.2f}")
    def report(name, pred, expect):
        """pred: label for the act she made; expect[a]: label if she made act a (same moments)."""
        r = (pred == yp)[felt].float().mean().item()
        e = (pred == EASED)[felt]; w = (yp == EASED)[felt]
        per = "  ".join(f"{ACTIONS[a]} {(expect[a] == EASED)[felt].float().mean():.2f}" for a in range(6))
        print(f"    {name:26} right {r:.2f}  eased found {e[w].float().mean():.2f}, false {e[~w].float().mean():.2f} | expects to be eased by: {per}", flush=True)
    for seed in range(SEEDS):
        leaf = PhasecyteLeaf(lambda x: x, pool, seed, 3, window=vb.WINDOW, class_cap=None, manifold=True, composer=True, verbose=False)
        labels = [f"g{int(v)}" for v in y]
        for s in range(0, len(Q), vb.WINDOW):
            leaf.mixed.observe(blur.see(Q[s:s + vb.WINDOW]), labels=labels[s:s + vb.WINDOW]); leaf.sub.end_task()
        names = leaf.member_names()
        def say(M):
            out = torch.tensor([int(names[c]) if c >= 0 else NEITHER for c in leaf.mixed.classify(blur.see(M))[0].tolist()])
            return torch.where(out < 0, NEITHER, out)
        report(f"leaf, seed {seed} ({len(leaf.mixed.classes)} classes)", say(Qp), [say(with_act(Pp[:-1], a)) for a in range(6)])
        ncls = len(leaf.mixed.classes)
    C = kmeans(Q, ncls, body.seed)
    km = lambda M: vote(torch.cdist(Q, C).argmin(1), y, torch.cdist(M, C).argmin(1))
    report(f"k-means ({ncls})", km(Qp), [km(with_act(Pp[:-1], a)) for a in range(6)])
    hers, hersp = body.read(torch.cat([torch.zeros(n, vb.LANG), P[:n]], 1))[0], body.read(torch.cat([torch.zeros(m, vb.LANG), Pp[:-1]], 1))[0]
    pair = lambda c, a: c * 6 + torch.as_tensor(a)  # no new leaf: a class of the copy's own body sense and the act, voting
    report("hers (class, act) voting", vote(pair(hers, A[1:]), y, pair(hersp, Ap[1:m + 1])), [vote(pair(hers, A[1:]), y, pair(hersp, a)) for a in range(6)])
    for a in range(6):                              # what really followed each act, lived moments in which she felt something
        m = (A[1:] == a) & (u[:-1] > 0)
        print(f"    truth, lived: after '{ACTIONS[a]}' ({int(m.sum())} moments) eased {(y[m] == EASED).float().mean():.2f}, tighter {(y[m] == UNEASY).float().mean():.2f}")


if __name__ == "__main__":
    body = vb.Body.load()
    F.own_channel(body); F.CORRIDOR = body.extra["world"].corridor
    ambient = vb.language_sense()(vb.wiki_states())
    log = torch.load(F.LOG, weights_only=False)
    X = torch.cat(log["X"][-DAYS_ON:])
    Xp = F.probe(ambient, body.seed)[0]
    P, Pp = body.part("soma", X), body.part("soma", Xp)
    u, up = X[:, F.UNEASE_CH] / 3.0, Xp[:, F.UNEASE_CH] / 3.0
    blur = copy.deepcopy(body.blur["soma"])
    pool = vb.genesis_pool(body.seed, ambient, corridor=F.CORRIDOR)[:, vb.LANG:]
    hers, hersp = body.read(X)[0], body.read(Xp)[0]
    if sys.argv[1:] == ["act"]:
        A, Ap = torch.cat(log["action"][-DAYS_ON:]), F.probe(ambient, body.seed)[3]
        act_mode(body, P, Pp, u, up, A, Ap, pool, blur); sys.exit()
    noise = F.NOISE_CH - vb.LANG
    quiet = [j for j in range(P.shape[1]) if j != noise]
    print(f"# expectation probe (plan 19): {len(X)} lived moments (fetal days {len(log['X']) - DAYS_ON + 1}-{len(log['X'])} of the copy), "
          f"{len(Xp)} unseen; strongly uneasy {(u > STRONG).float().mean():.2f} lived, {(up > STRONG).float().mean():.2f} unseen; "
          f"her body sense {len(body.soma.mixed.classes)} classes, unease seen in {int(blur.steps[F.UNEASE_CH - vb.LANG])} steps; "
          f"toy leaves, {SEEDS} seeds; no organism touched", flush=True)
    for h in HORIZONS:
        y, yp = followed(u, h), followed(up, h)
        k = yp >= 0
        base = max((yp[k] == UNEASY).float().mean().item(), 1 - (yp[k] == UNEASY).float().mean().item())
        print(f"\n  {h} moment{'s' if h > 1 else ''} ahead ({15 * h} minutes): base {base:.2f}; unease follows {(yp[k] == UNEASY).float().mean():.2f} of unseen moments", flush=True)
        rows, ncls = [], 0
        for seed in range(SEEDS):
            pred, ncls = leaf_life(P, Pp, y, pool, blur, seed)
            rows.append(row(f"leaf, seed {seed} ({ncls} classes)", pred, yp, up))
        if SEEDS > 1:
            m = np.nanmean(np.array(rows), 0)
            print(f"    leaf, mean of {SEEDS}: right {m[0]:.2f}, uneasy found {m[1]:.2f}, not strongly uneasy now {m[2]:.2f}, feeling nothing now {m[3]:.2f}")
        row("hers (the copy's body sense)", vote(hers, y, hersp), yp, up)
        C = kmeans(P, ncls, body.seed)
        row(f"k-means ({ncls})", vote(torch.cdist(P, C).argmin(1), y, torch.cdist(Pp, C).argmin(1)), yp, up)
        C = kmeans(P[:, quiet], ncls, body.seed)
        row("k-means, random channel not shown", vote(torch.cdist(P[:, quiet], C).argmin(1), y, torch.cdist(Pp[:, quiet], C).argmin(1)), yp, up)
        row("same as now", torch.where(up > STRONG, UNEASY, NEITHER), yp, up)
