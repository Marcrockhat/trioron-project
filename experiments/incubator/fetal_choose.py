"""Stage 2b in a world that calls: she chooses (plan §27).  THROWAWAY COPIES ONLY.

Rocky s075, to the draft of §27 (CA-CE): "Yes. Try it."
Given, one inherited rule: she prefers to feel less (fullness + emptiness, alike).  Hers: her
body-sense classes and a LEDGER of consequence beside the organ: for the class she was in and
the act that followed (still included), the change in what she felt over the next H moments,
averaged over the times she lived that pair.  The phasecyte is untouched (rule 25).
  urge        a kick still arises by itself one moment in six (2a); with AIM=1 it is the possible act she has
              lived least often from the class she is in, not any possible act
  holds back  an urge whose pair troubles her more than staying still (by MARGIN) is not done
  starts      with no urge, the possible act whose pair eases her most, if it beats still by MARGIN
  unknown     a pair lived under MIN times says nothing: she does what 2a did
The ledger is rebuilt at the start of every day from ALL the moments she has lived (2a and
2b), read through her classes as they then are (class numbers move when classes fold), and
is fixed through that day.

    live    VEE_HOME=<copy, stage file fetal_b>: DAYS further days choosing; log HOME/choose_log.pt
    minds   VEE_HOME=<a 2a body, only read>: the same world, days, urges and ledger with no body
            learning, driven by: her classes frozen as at the end of 2a, the same shuffled over
            the lived moments, a k-means of 20, ONE class; and the habits of world_check.py
    needs   as minds, but the classes are GIVEN from the two numbers the scripted reader reads (plan 29)
    read    VEE_HOME=<a body after live, or a 2a body that went on kicking>: her last LAST days

Every command also gives UNSEEN days in a fresh world, learning off, ledger fixed.
    WORTH=follows|does (live): her body sense's fourth organ carries a division out only when it pays (plan 28)
Env: DAYS=30 LAST=10 UNSEEN=20 DAY_BUDGET=900 H=96 Z=2 MARGIN=0 MEAN=1 AIM=0
"""
from __future__ import annotations
import copy, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(__file__))
import vee_body as vb
import fetal as F
import world_check as wc
from germline_checks import kmeans
from world import ACTIONS, HOLD_CALLS, PER_DAY, World

E = lambda k, d: type(d)(os.environ.get(k, d))
DAYS, LAST, UNSEEN, DAY_BUDGET = E("DAYS", 30), E("LAST", 10), E("UNSEEN", 20), E("DAY_BUDGET", 900.0)
# the ledger: moments it looks ahead; lived times before a pair counts; the margin over still = MARGIN + Z standard errors of
# the difference between the two pairs; MEAN=1 what she felt on average over the H moments, 0 = only at the H-th
# (plan 27.8's first trial: H=8 Z=0 MARGIN=0.01 MEAN=0; the second, 27.9: the defaults)
H, MIN, MARGIN, Z, MEAN = E("H", 96), 3, E("MARGIN", 0.0), E("Z", 2.0), E("MEAN", 1)
WORTH, ZP, MINP = E("WORTH", ""), 3.0, 5    # plan 28: "" = divisions as before; "follows" / "does" = a held division of her body
# sense is carried out only when its two children are followed by different things (ZP standard errors, MINP lived times each)
RESP = E("RESP", "")                        # plan 32: her body sense's classes are cut where the response changes; "q" the leaves under
# the node cut become its two sides, "p" each leaf that straddles the cut is divided (plan 30's a|ac|abc: git 65517f5)
assert RESP in ("", "q", "p")
RCELL = E("RCELL", "")                      # plan 32.9: "canon" a grown cell's column is read from her canonical pockets; "lived" the search
assert RCELL in ("", "canon", "lived")      # scores a pair as its cell would live it; "" as first tried (32.8)
AIM = E("AIM", 0)                           # 1 = urges aimed at the pair she has lived least (plan 27.10)
NA, RAM = len(ACTIONS), 69
NEEDS = len(sys.argv) > 1 and sys.argv[1] == "needs"
HD, LG = ACTIONS.index("hold"), ACTIONS.index("let go")
LOG = f"{vb.HOME}/choose_log.pt"
assert "/copies/" in os.path.abspath(vb.HOME), "choosing is tried on throwaway copies only (plan 27)"
felt_of = lambda X: (X[:, F.FEEL_FULL] + X[:, F.FEEL_EMPTY]) / 3.0


def ledger(cls: torch.Tensor, act: torch.Tensor, felt: torch.Tensor, n: int):
    """[n classes, acts] mean change in what she felt over H moments after (class of moment i, act of moment i+1); the counts;
    and the standard error of each mean."""
    N = len(felt) - H
    idx = cls[:N] * NA + act[1:N + 1]
    cnt = torch.bincount(idx, minlength=n * NA).float()
    cs = torch.cat([torch.zeros(1), felt.cumsum(0)])
    d = ((cs[H + 1:] - cs[1:N + 1]) / H if MEAN else felt[H:]) - felt[:N]
    mean = torch.zeros(n * NA).index_add_(0, idx, d) / cnt.clamp(min=1)
    var = (torch.zeros(n * NA).index_add_(0, idx, d * d) / cnt.clamp(min=1) - mean ** 2).clamp(min=0) * cnt / (cnt - 1).clamp(min=1)
    return mean.view(n, NA), cnt.view(n, NA), (var / cnt.clamp(min=1)).sqrt().view(n, NA)


def choose(L, c: int, urge: int, ok: list[int]) -> tuple[int, int]:
    """(the act, what decided it: 0 as 2a, 1 held back, 2 started).  ``L`` = the ledger's (means, counts, standard errors)."""
    T, cnt, se = L
    if cnt[c, 0] < MIN: return urge, 0
    need = lambda a: MARGIN + Z * float((se[c, a] ** 2 + se[c, 0] ** 2).sqrt())
    if urge:
        return (0, 1) if cnt[c, urge] >= MIN and T[c, urge] > T[c, 0] + need(urge) else (urge, 0)
    known = [a for a in ok if cnt[c, a] >= MIN and T[c, a] < T[c, 0] - need(a)]
    return (min(known, key=lambda a: float(T[c, a])), 2) if known else (0, 0)


def day_of(world, g, k, ambient, noise, x, act_of):
    """One day; ``act_of(x before, urge, possible acts, world) -> (act, why)``.  Inputs [96, 148], acts, urges, why."""
    X, A, U, W = [], [], [], []
    for _ in range(PER_DAY):
        ok = [a for a in range(1, NA) if world.can(a)]
        urge = int(k.choice(ok)) if k.random() < F.P_KICK else 0
        a, why = act_of(x, urge, ok, world)
        if a and not world.can(a): a = 0
        raw, _ = world.step(a)
        i = int(g.integers(len(ambient))) if ambient is not None and g.random() < F.P_TEXT else -1
        x = vb.moment(ambient[i] if i >= 0 else None, raw, action=a)
        if noise is not None: x[F.NOISE_CH] = float(noise.standard_normal())
        x[F.FEEL_FULL], x[F.FEEL_EMPTY] = 3.0 * world.fullness, 3.0 * world.empty
        X.append(x); A.append(a); U.append(urge); W.append(why)
    return torch.stack(X), torch.tensor(A), torch.tensor(U), torch.tensor(W)


def by_ledger(L, one):
    """With AIM, an urge is no longer any possible act: it is the possible act she has lived least often from the class she is in."""
    today = torch.zeros_like(L[1])
    def act_of(x, urge, ok, w):
        c = int(one(x[None]))
        if urge and AIM:
            n = L[1][c] + today[c]
            least = [a for a in ok if n[a] == min(n[b] for b in ok)]
            urge = least[urge % len(least)]
        a, why = choose(L, c, urge, ok)
        today[c, a] += 1
        return a, why
    return act_of


def by_habit(fn, g):
    return lambda x, urge, ok, w: (fn(w, (float(x[RAM]) + 1) / 2, g), 0)


def unseen(seed: int, corridor: float, act_of) -> tuple[torch.Tensor, torch.Tensor]:
    """UNSEEN days in a fresh world of her kind; nothing learns.  Inputs and acts."""
    w, k = World(9100 + seed, corridor=corridor, calls=True), np.random.default_rng(9700 + seed)
    nz = np.random.default_rng(9800 + seed) if F.NOISE_CH >= 0 else None
    x, Xs, As = vb.moment(None, w.step(0)[0], action=0), [], []
    for _ in range(UNSEEN):
        X, A, _, _ = day_of(w, None, k, None, nz, x, act_of)
        x = X[-1]; Xs.append(X); As.append(A)
    return torch.cat(Xs), torch.cat(As)


def row(label: str, X: torch.Tensor, A: torch.Tensor, Xu: torch.Tensor, Au: torch.Tensor, why: torch.Tensor | None = None) -> None:
    sh = lambda A: f"{(A == HD).float().mean():.2f} / {(A == LG).float().mean():.2f} / {((A != HD) & (A != LG) & (A != 0)).float().mean():.2f}"
    f = lambda X: f"{felt_of(X).mean():.3f} ({X[:, F.FEEL_FULL].mean() / 3:.3f} + {X[:, F.FEEL_EMPTY].mean() / 3:.3f})"
    extra = "" if why is None else f" | held back {(why == 1).float().mean():.3f}, started {(why == 2).float().mean():.3f} of moments"
    print(f"  {label:34} last {LAST} lived days {f(X)}  acts {sh(A)} | {UNSEEN} unseen days {f(Xu)}  acts {sh(Au)}{extra}", flush=True)


def worth(body, X, A, felt) -> tuple[int, int]:
    """Mark the pairs her body sense's fourth organ holds: does the division pay?  (pairs judged, pairs that pay).
    follows: after some act (still included) the two children are followed by a different change in what she feels;
    does:    the ADVANTAGE of some act over staying still differs between the two children."""
    from trioron.organs.fourth import _side
    from trioron.pcll import N_QUANTA
    import math
    m = body.soma.mixed; court = m.court
    Zx = torch.exp(1j * 2 * math.pi * m.pockets_of(body.seen("soma", body.part("soma", X))) / N_QUANTA)
    cls = m._margins(Zx)[0]
    N = len(felt) - H
    cs = torch.cat([torch.zeros(1), felt.cumsum(0)])
    d, act = (cs[H + 1:] - cs[1:N + 1]) / H - felt[:N], A[1:N + 1]
    names, judged, pay = [c.name for c in m.classes], 0, 0
    def stat(v): return (float(v.mean()), float(v.var() / len(v))) if len(v) >= MINP else None
    for parent, pairs in court.held.items():
        if parent not in names: continue
        rows = (cls[:N] == names.index(parent)).nonzero().flatten()
        for p in pairs.values():
            p["pays"] = False
            if not len(rows) or Zx.shape[1] < p["T"].shape[1]: continue
            side = _side(p, Zx[rows]); judged += 1
            S = [[stat(d[rows][(side == i) & (act[rows] == a)]) for a in range(NA)] for i in (0, 1)]
            for a in range(NA):
                if WORTH == "follows" and S[0][a] and S[1][a]:
                    diff, var = S[0][a][0] - S[1][a][0], S[0][a][1] + S[1][a][1]
                elif WORTH == "does" and a and all(S[i][b] for i in (0, 1) for b in (0, a)):
                    diff = (S[0][a][0] - S[0][0][0]) - (S[1][a][0] - S[1][0][0])
                    var = sum(S[i][b][1] for i in (0, 1) for b in (0, a))
                else: continue
                if abs(diff) > ZP * max(var, 1e-12) ** 0.5: p["pays"] = True
            pay += p["pays"]
    return judged, pay


def respond(body, X, A, felt) -> str:
    """Hand her body sense's response rule every moment she has lived: its class, the act that followed, and what followed
    over the next LOOK moments (plan 32, RC: the search looks 8 ahead; the ledger she chooses by keeps H)."""
    from trioron.organs.response import LOOK, Response
    from trioron.pcll import N_QUANTA
    import math
    m = body.soma.mixed
    if getattr(m, "response", None) is None: m.response = Response(mode=RESP, cell=RCELL)
    q = m.pockets_of(body.seen("soma", body.part("soma", X)))
    own = m.substrate.scheduler._last_receptor_q.clone()
    cls = m._margins(torch.exp(1j * 2 * math.pi * q / N_QUANTA))[0]
    N = len(felt) - LOOK
    cs = torch.cat([torch.zeros(1), felt.cumsum(0)])
    r = m.response
    r.mark(m, q[:N], cls[:N], A[1:N + 1], (cs[LOOK + 1:] - cs[1:N + 1]) / LOOK - felt[:N], (torch.arange(N) // PER_DAY) % 2, NA, raw=own[:N])
    pr = lambda p: f"node {p['node']} " + (f"column {p['col']}" if p["spec"] is None else f"columns {p['spec'].i}, {p['spec'].j} weights {tuple(round(w, 2) for w in p['spec'].w)}") \
        + f" cut {p['cut']:.0f} score {p['score']:.1f} over bar {p['bar']:.1f} sides {len(p['sides'][0])} / {len(p['sides'][1])}"
    return (f", her acts change {len(r.cols)} columns, act pairs {[(ACTIONS[a], ACTIONS[b]) for a, b in r.pairs]}, searched (node, moments, score, bar) {r.tried}, "
            f"to cut [{'; '.join(pr(p) for p in r.proposals)}]; so far {r.done}")


class Hers:
    """Her body-sense classes, read through the body as it stands (learning or frozen)."""
    def __init__(self, body): self.body, self.m = body, body.soma.mixed
    def see(self, X): return self.body.seen("soma", self.body.part("soma", X))
    def all(self, X): return self.m.classify(self.see(X))[0].clamp(min=0), len(self.m.classes)
    def one(self, x): return self.m.classify(self.see(x))[0].clamp(min=0)


def live(ambient):
    vb.require_stage("fetal_b")
    body = vb.Body.load(); ex = body.extra
    F.own_channel(body); assert F.CALLS, "her world does not call"
    base = torch.load(F.LOG, weights_only=False)
    X0, A0 = torch.cat(base["X"]), torch.cat(base["action"])
    log = torch.load(LOG, weights_only=False) if os.path.exists(LOG) else {"X": [], "action": [], "urge": [], "why": [], "classes": [], "secs": []}
    ex.setdefault("choose_day", 0)
    hers = Hers(body)
    while ex["choose_day"] < DAYS:
        t0 = time.time()
        X, A = torch.cat([X0] + log["X"]), torch.cat([A0] + log["action"])
        note = ""
        if WORTH:
            body.soma.mixed.court.consequence = WORTH
            note = ", pairs judged %d, pay %d" % worth(body, X, A, felt_of(X))
        if RESP: note = respond(body, X, A, felt_of(X))
        cls, n = hers.all(X)
        L = ledger(cls, A, felt_of(X), n); cnt = L[1]
        Xd, Ad, Ud, Wd = day_of(ex["world"], ex["rng"], ex["kicks"], ambient, ex.get("noise") if F.NOISE_CH >= 0 else None, X[-1], by_ledger(L, hers.one))
        for i in range(0, PER_DAY, vb.WINDOW):
            body.live(Xd[i:i + vb.WINDOW])
        ex["day"] += 1; ex["fetal_day"] += 1; ex["choose_day"] += 1
        for key, v in (("X", Xd), ("action", Ad), ("urge", Ud), ("why", Wd)): log[key].append(v)
        log["classes"].append(dict(body.classes)); log["secs"].append(time.time() - t0)
        body.save(); torch.save(log, LOG + ".tmp"); os.replace(LOG + ".tmp", LOG)
        print(f"  choosing day {ex['choose_day']:3}: felt {felt_of(Xd).mean():.3f}, acts {int((Ad != 0).sum())} (held back {int((Wd == 1).sum())}, started {int((Wd == 2).sum())}), "
              f"pairs known {(cnt >= MIN).float().mean():.2f}{note}, classes {body.classes}, {log['secs'][-1]:.1f} s", flush=True)
        if log["secs"][-1] > DAY_BUDGET:
            raise SystemExit(f"ALARM: choosing day {ex['choose_day']} took {log['secs'][-1]:.1f} s, over the budget; stopped, state kept")
    print("the days are lived; for Rocky to read, no stage is promoted by code", flush=True)


def read(ambient):
    body = vb.Body.load(); ex = body.extra
    F.own_channel(body)
    base = torch.load(F.LOG, weights_only=False)
    name = os.path.basename(os.path.normpath(vb.HOME))
    if not os.path.exists(LOG):                                         # a 2a body that went on kicking: the control body
        X, A = torch.cat(base["X"][-LAST:]), torch.cat(base["action"][-LAST:])
        print(f"# {name}: seed {body.seed}, {ex['fetal_day']} fetal days, never chose (the control body); classes {body.classes}")
        Xu, Au = unseen(body.seed, ex["world"].corridor, by_habit(wc.kicker, np.random.default_rng(body.seed)))
        return row("control body (2a kicker)", X, A, Xu, Au)
    log = torch.load(LOG, weights_only=False)
    X, A = torch.cat(base["X"] + log["X"]), torch.cat(base["action"] + log["action"])
    hers = Hers(body)
    cls, n = hers.all(X)
    L = ledger(cls, A, felt_of(X), n); cnt = L[1]
    print(f"# {name}: seed {body.seed}, {ex['fetal_day']} fetal days, the last {ex['choose_day']} choosing; classes {body.classes}, "
          f"body sense in use over her choosing days {cls[len(X) - len(log['X']) * PER_DAY:].unique().numel()}; pairs known {(cnt >= MIN).float().mean():.2f}; "
          f"classes at the first / last choosing day {log['classes'][0]['soma']} / {log['classes'][-1]['soma']}; seconds a day {sum(log['secs']) / len(log['secs']):.1f}")
    Xu, Au = unseen(body.seed, ex["world"].corridor, by_ledger(L, hers.one))
    row("she chooses (her body, living)", torch.cat(log["X"][-LAST:]), torch.cat(log["action"][-LAST:]), Xu, Au, torch.cat(log["why"][-LAST:]))
    m = hers.m
    r = getattr(m, "response", None)
    if r is not None or m.specs:
        Xl = torch.cat(log["X"][-LAST:]); cl = hers.all(Xl)[0]
        print(f"  response rule: {getattr(r, 'done', None)}; cells across two columns (column, column, weights): "
              f"{[(s.i, s.j, tuple(round(w, 2) for w in s.w)) for s in m.specs]}; classes by moments of her last {LAST} days: "
              f"{sorted(torch.bincount(cl).tolist(), reverse=True)[:12]}")
        for c in getattr(r, "cuts", []):
            print(f"    cut at sitting {c['period']}: node {c['node']} ({c['leaves']} leaves), column {c['col']}"
                  + (f" = columns {c['spec'].i}, {c['spec'].j} weights {tuple(round(w, 2) for w in c['spec'].w)}" if c["spec"] is not None else "")
                  + f", cut {c['cut']:.0f}, score {c['score']:.1f} over bar {c['bar']:.1f}")
        if hasattr(r, "follows"):
            print(f"    membership (column, moments of her last {LAST} days under the cut, share in a class on their own side): "
                  f"{[(c, n, round(s, 3)) for c, n, s in r.follows(m, m.pockets_of(hers.see(Xl)), cl)]}")
    U, W = torch.cat(log["urge"][-LAST:]), torch.cat(log["why"][-LAST:])
    calm = felt_of(torch.cat(log["X"][-LAST:])) < 0.02
    prev = torch.cat([torch.tensor([False]), calm[:-1]])
    m = (U != 0) & prev
    print(f"  urges when she felt nothing: {int(m.sum())}, carried out {(W[m] != 1).float().mean() if m.any() else float('nan'):.2f}; "
          f"acts a day {(torch.cat(log['action'][-LAST:]) != 0).sum().item() / LAST:.1f}")


def minds(ambient):
    vb.require_stage("fetal")
    body = vb.Body.load(); ex = body.extra                              # only read: never lived, never saved
    F.own_channel(body); assert F.CALLS, "her world does not call"
    base = torch.load(F.LOG, weights_only=False)
    X0, A0 = torch.cat(base["X"]), torch.cat(base["action"])
    hers = Hers(body)
    cls0, n = hers.all(X0)
    C = kmeans(hers.see(X0), 20, body.seed)
    km = lambda X: torch.cdist(hers.see(X), C).argmin(1)
    zero = lambda X: torch.zeros(len(X), dtype=torch.long)
    name = os.path.basename(os.path.normpath(vb.HOME))
    print(f"# {name}: seed {body.seed}, read at fetal day {ex['fetal_day']}; the same {DAYS} days from her world as it stood, no body learning; "
          f"ledger {H} moments ahead ({'mean over them' if MEAN else 'the last one'}), a pair counts after {MIN}, margin {MARGIN} + {Z} standard errors; urges {'aimed at the least lived pair' if AIM else 'any possible act'}")
    rows = (("her classes, frozen at the end of 2a", lambda X: hers.all(X)[0], n, False),
            ("the same, shuffled over lived moments", lambda X: hers.all(X)[0], n, True),
            ("k-means of 20", km, 20, False), ("one class for everything", zero, 1, False))
    if NEEDS:                                                           # plan 29: are the classes the limit?  Classes GIVEN from
        held = lambda X: ((X[:, 106] + 1) * 2).round().long().clamp(0, 4)     # the two numbers the scripted reader reads, both in
        part = lambda X: (X[:, RAM] + 1) / 2 - HOLD_CALLS * held(X)           # her body sense: things held, memory less her own
        cut = lambda v, k, lo=0.2, hi=0.9: ((v - lo) / (hi - lo) * k).long().clamp(0, k - 1)
        rows = (("held x memory less hers, cut at .5", lambda X: held(X) * 2 + (part(X) > 0.5).long(), 10, False),
                ("held x memory less hers, 5 bins", lambda X: held(X) * 5 + cut(part(X), 5), 25, False),
                ("held x memory as read, 5 bins", lambda X: held(X) * 5 + cut((X[:, RAM] + 1) / 2, 5, 0.2, 1.0), 25, False),
                ("memory less hers only, cut at .5", lambda X: (part(X) > 0.5).long(), 2, False),
                ("held only", held, 5, False),
                ("memory as read only, cut at .6", lambda X: ((X[:, RAM] + 1) / 2 > 0.6).long(), 2, False),
                ("memory as read only, 5 bins", lambda X: cut((X[:, RAM] + 1) / 2, 5, 0.2, 1.0), 5, False),
                ("memory less hers only, 5 bins", lambda X: cut(part(X), 5), 5, False))
        if os.environ.get("EQUAL"):                                     # plan 30.2: can a column of EQUAL weights carry it?  (the composer's
            dif = lambda X: X[:, RAM] - X[:, 106]                       # linear cell is a sum or a difference of two columns, as she reads them)
            rows = tuple((f"memory - held as read, cut at {t:+.1f}", (lambda t: lambda X: (dif(X) > t).long())(t), 2, False) for t in (-0.5, 0.0, 0.5, 1.0)) \
                + (("memory - held as read, 5 bins", lambda X: cut(dif(X), 5, -2.0, 2.0), 5, False),)
    for label, many, k, shuffle in rows:
        w, g, kk, nz = (copy.deepcopy(ex.get(q)) for q in ("world", "rng", "kicks", "noise"))
        gen = torch.Generator().manual_seed(body.seed)
        Xs, As, Ws, cls = [X0], [A0], [], many(X0)
        for _ in range(DAYS):
            X, A = torch.cat(Xs), torch.cat(As)
            L = ledger(cls[torch.randperm(len(cls), generator=gen)] if shuffle else cls, A, felt_of(X), k)
            Xd, Ad, _, Wd = day_of(w, g, kk, ambient, nz if F.NOISE_CH >= 0 else None, X[-1], by_ledger(L, many))
            Xs.append(Xd); As.append(Ad); Ws.append(Wd); cls = torch.cat([cls, many(Xd)])
        X, A = torch.cat(Xs), torch.cat(As)
        L = ledger(cls[torch.randperm(len(cls), generator=gen)] if shuffle else cls, A, felt_of(X), k)
        Xu, Au = unseen(body.seed, ex["world"].corridor, by_ledger(L, many))
        row(label, torch.cat(Xs[-LAST:]), torch.cat(As[-LAST:]), Xu, Au, torch.cat(Ws[-LAST:]))
    for h, fn in wc.HABITS:
        if h not in (("reads the state",) if NEEDS else ("still", "holds 4", "kicker (2a)", "reads the state")): continue
        w, g, kk, nz = (copy.deepcopy(ex.get(q)) for q in ("world", "rng", "kicks", "noise"))
        hg, x, Xs, As = np.random.default_rng(body.seed), X0[-1], [], []
        for _ in range(DAYS):
            Xd, Ad, _, _ = day_of(w, g, kk, ambient, nz if F.NOISE_CH >= 0 else None, x, by_habit(fn, hg))
            x = Xd[-1]; Xs.append(Xd); As.append(Ad)
        Xu, Au = unseen(body.seed, ex["world"].corridor, by_habit(fn, np.random.default_rng(body.seed)))
        row(f"habit: {h}", torch.cat(Xs[-LAST:]), torch.cat(As[-LAST:]), Xu, Au)


if __name__ == "__main__":
    {"live": live, "read": read, "minds": minds, "needs": minds}[sys.argv[1]](vb.language_sense()(vb.wiki_states()))
