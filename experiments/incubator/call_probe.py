"""Do her classes tell what an act will do HERE, and which act a call asks for?  Read-only.

Rocky s075: a class is something that directs a correct response; "I think what we did before
is okay, only the target is wrong and the gate is wrong. Can you check it again?"  Plan 25.5.
Her spontaneous kicks tried every possible act in every state, so the question can be put to
a saved body without anything being lived:
  table        from her lived fetal moments: the body-sense class she was in BEFORE an act, the
               act, the change that followed in four readings (RAM used, CPU busy, held, marks);
               a pair lived fewer than 3 times falls back to the act alone
  consequence  on 5 unseen days: how much better the table forecasts the change than the act
               alone does (1 - error / error of the act alone; 0 = the class adds nothing)
  work         the one act whose consequence depends on the state: it raises CPU in a quiet
               world, hardly in a busy one.  Her forecast in each, beside what really followed
  the call     memory strained (RAM used >= .80, an inherited rule as plan 12.2) -> the act her
               table says lowers RAM most, still if none does.  Right: let go while she holds
               something; never hold.
Controls on the same numbers: a k-means with as many classes as she holds, a k-means of 20,
ONE class for everything, and her classes shuffled over the lived moments.

A body born in a world that calls (plan §26, world.py calls=True) is read another way: her
table DRIVES the world.  From her lived fetal moments: the body-sense class before an act, the
act, the change in what she felt (fullness + emptiness).  Then a fresh world of ROLL days, in
which each moment's act is the one her table says eases her most from the class she is in
(still unless it beats staying still by MARGIN).  Her body only classifies: nothing is lived,
learned or saved.  Read: what she would feel a moment.  Beside her, the same with a k-means,
with one class, with her classes shuffled; and the habits of world_check.py (the best fixed
habit, the 2a kicker, the scripted reading of the state).

    VEE_HOME=outputs/incubator/<home> python3 experiments/incubator/call_probe.py     Env: ROLL=20
"""
from __future__ import annotations
import os, sys
import torch
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(__file__))
import vee_body as vb
import fetal as F
from germline_checks import kmeans
from world import ACTIONS, HIDDEN

RAM, CPU, HELD, MARKS = 69, 74, 106, 107          # columns of her 148 numbers
COLS = [RAM, CPU, HELD, MARKS]
STRAIN = 2 * 0.80 - 1                               # RAM used .80 as the reading shows it
MIN = 3
NA = len(ACTIONS)


def table(cls, act, d, n):
    """[n classes, acts, readings] mean change, the act-alone mean where a pair was lived under MIN times; and the counts."""
    alone = torch.stack([d[act == a].mean(0) if (act == a).any() else torch.zeros(d.shape[1]) for a in range(NA)])
    idx = cls * NA + act
    cnt = torch.bincount(idx, minlength=n * NA).float()
    tot = torch.zeros(n * NA, d.shape[1]).index_add_(0, idx, d)
    T = torch.where((cnt >= MIN)[:, None], tot / cnt.clamp(min=1)[:, None], alone.repeat(n, 1))
    return T.view(n, NA, -1), cnt.view(n, NA), alone


def read(name, cls, clsp, n, act, d, actp, dp, Xp_before, Hp_before):
    T, cnt, alone = table(cls, act, d, n)
    pred, base = T[clsp, actp], alone[actp]
    skill = lambda j: 1 - ((pred[:, j] - dp[:, j]) ** 2).mean().item() / max(((base[:, j] - dp[:, j]) ** 2).mean().item(), 1e-12)
    cover = (cnt[clsp, actp] >= MIN).float().mean().item()
    w = ACTIONS.index("work"); m = actp == w
    quiet, busy = m & (Hp_before[:, HIDDEN.index("busy")] == 0), m & (Hp_before[:, HIDDEN.index("busy")] == 1)
    # the call: memory strained -> the act forecast to lower RAM most, still unless it beats half of what a let go does on average
    lg, hd = ACTIONS.index("let go"), ACTIONS.index("hold")
    margin = 0.5 * alone[lg, 0].abs().item()
    f = T[clsp][:, :, 0]                                               # forecast RAM change per act, per unseen moment
    choice = torch.where(f.min(1).values < -margin, f.argmin(1), torch.zeros(len(f), dtype=torch.long))
    strained = Xp_before[:, RAM] >= STRAIN
    holding = Xp_before[:, HELD] > -1
    a, b, c = strained & holding, strained & ~holding, ~strained & holding
    s = lambda mask, v: (choice[mask] == v).float().mean().item() if mask.any() else float("nan")
    print(f"  {name:34} pairs known {cover:.2f} | adds to the forecast: RAM {skill(0):+.2f}  CPU {skill(1):+.2f} | "
          f"work, CPU forecast in a quiet / busy world {pred[quiet, 1].mean():+.2f} / {pred[busy, 1].mean():+.2f} | "
          f"strained and holding: lets go {s(a, lg):.2f}, holds {s(a, hd):.2f} | strained, holding nothing: holds {s(b, hd):.2f}")
    return int(a.sum()), int(b.sum()), dp[quiet, 1].mean().item(), dp[busy, 1].mean().item(), int(quiet.sum()), int(busy.sum())


ROLL, MARGIN = int(os.environ.get("ROLL", 20)), 0.01


def rollout(policy, seed, corridor, noise_ch):
    """A fresh world with calls, ROLL days; ``policy(world, moment before, rng) -> act``.  Returns [moments, 2] felt and the acts."""
    import numpy as np
    from world import PER_DAY, World
    w, g = World(9100 + seed, corridor=corridor, calls=True), np.random.default_rng(seed)
    nz, x, felt, acts = np.random.default_rng(9800 + seed), None, [], []
    for _ in range(ROLL * PER_DAY):
        a = policy(w, x, g) if x is not None else 0
        if not w.can(a): a = 0                                         # an act that cannot happen does nothing
        raw, _ = w.step(a)
        x = vb.moment(None, raw, action=a)
        if noise_ch >= 0: x[noise_ch] = float(nz.standard_normal())
        x[F.FEEL_FULL], x[F.FEEL_EMPTY] = 3.0 * w.fullness, 3.0 * w.empty
        felt.append((w.fullness, w.empty)); acts.append(a)
    return torch.tensor(felt), torch.tensor(acts)


def calls_main(body):
    import world_check as wc
    ex = body.extra
    log = torch.load(F.LOG, weights_only=False)
    X, A = torch.cat(log["X"]), torch.cat(log["action"])
    m = body.soma.mixed
    see = lambda M: body.seen("soma", body.part("soma", M))
    S = see(X)
    n = len(m.classes)
    hers = m.classify(S)[0].clamp(min=0)
    felt = (X[:, F.FEEL_FULL] + X[:, F.FEEL_EMPTY]) / 3.0
    act, d = A[1:], (felt[1:] - felt[:-1])[:, None]
    name = os.path.basename(os.path.normpath(vb.HOME))
    used = hers.unique().numel()
    print(f"# the call, {name}: seed {body.seed}, {ex['fetal_day']} fetal days in a world that calls, {len(act)} lived steps; body sense {n} classes held, "
          f"{used} in use; {ROLL} unseen days driven by her table, her body only classifies; one body, one seed")
    print(f"  {'who chooses':36} fullness  emptiness  sum     acts: hold / let go / other")

    def table_policy(cls_lived, k, classify):
        T = table(cls_lived, act, d, k)[0][:, :, 0]
        def policy(w, x, g):
            f = T[int(classify(x[None]))]
            a = int(f.argmin())
            return a if f[a] < f[0] - MARGIN else 0
        return policy
    her = lambda x: m.classify(see(x))[0].clamp(min=0)
    g = torch.Generator().manual_seed(body.seed)
    rows = [("her body sense", table_policy(hers[:-1], n, her)),
            ("hers, shuffled over lived moments", table_policy(hers[:-1][torch.randperm(len(act), generator=g)], n, her))]
    for k in sorted({n, used, 20}, reverse=True):
        C = kmeans(S, k, body.seed)
        rows.append((f"k-means of {k}", table_policy(torch.cdist(S, C).argmin(1)[:-1], k, lambda x, C=C: torch.cdist(see(x), C).argmin(1))))
    rows.append(("one class for everything", table_policy(torch.zeros(len(act), dtype=torch.long), 1, lambda x: 0)))
    ram = lambda x: (float(x[RAM]) + 1) / 2
    rows += [(f"habit: {h}", (lambda fn: lambda w, x, g: fn(w, ram(x), g))(fn)) for h, fn in wc.HABITS if h in ("still", "holds 4", "kicker (2a)", "reads the state")]
    lg, hd = ACTIONS.index("let go"), ACTIONS.index("hold")
    for label, pol in rows:
        f, a = rollout(pol, body.seed, ex["world"].corridor, ex.get("noise_ch", -1))
        print(f"  {label:36} {f[:, 0].mean():.3f}     {f[:, 1].mean():.3f}      {f.sum(1).mean():.3f}   "
              f"{(a == hd).float().mean():.2f} / {(a == lg).float().mean():.2f} / {((a != hd) & (a != lg) & (a != 0)).float().mean():.2f}", flush=True)


if __name__ == "__main__":
    body = vb.Body.load()
    ex = body.extra
    F.own_channel(body); F.CORRIDOR = getattr(ex["world"], "corridor", 0.0)
    if F.CALLS:
        calls_main(body); raise SystemExit
    log = torch.load(F.LOG, weights_only=False)
    X, Hd, A = (torch.cat(log[k]) for k in ("X", "hidden", "action"))
    Xp, Hp, _, Ap = F.probe(vb.language_sense()(vb.wiki_states()), body.seed)
    m = body.soma.mixed
    S, Sp = (body.seen("soma", body.part("soma", M)) for M in (X, Xp))
    n = len(m.classes)
    hers, hersp = m.classify(S)[0].clamp(min=0), m.classify(Sp)[0].clamp(min=0)
    act, actp = A[1:], Ap[1:]                                          # the act of moment t, the class of moment t-1
    d, dp = X[1:, COLS] - X[:-1, COLS], Xp[1:, COLS] - Xp[:-1, COLS]
    name = os.path.basename(os.path.normpath(vb.HOME))
    print(f"# the call, {name}: seed {body.seed}, {ex['fetal_day']} fetal days, {len(act)} lived steps, {len(actp)} unseen; body sense {n} classes held, "
          f"{hers.unique().numel()} in use; read-only; one body, one seed")
    rows = [("her body sense", hers[:-1], hersp[:-1], n)]
    g = torch.Generator().manual_seed(body.seed)
    rows.append(("hers, shuffled over lived moments", hers[:-1][torch.randperm(len(act), generator=g)], hersp[:-1], n))
    for k in sorted({n, hers.unique().numel(), 20}, reverse=True):
        C = kmeans(S, k, body.seed)
        rows.append((f"k-means of {k}", torch.cdist(S, C).argmin(1)[:-1], torch.cdist(Sp, C).argmin(1)[:-1], k))
    rows.append(("one class for everything", torch.zeros(len(act), dtype=torch.long), torch.zeros(len(actp), dtype=torch.long), 1))
    for r in rows:
        out = read(*r, act, d, actp, dp, Xp[:-1], Hp[:-1])
    print(f"  what really followed a work kick, CPU: quiet world {out[2]:+.2f} ({out[4]} kicks), busy world {out[3]:+.2f} ({out[5]}); "
          f"unseen moments strained and holding {out[0]}, strained and holding nothing {out[1]}")
