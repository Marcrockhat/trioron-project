"""Does the world call?  A check of the world alone — no organism, nothing lived (plan §26.1 row 2).

Rocky s075: "Yes we need a re-design" ... "Yes, build and run step 1."  Plan 25.8 found that
in the homes' world one class for everything answers the only call.  A world is a test of
"a class directs a response" only if NO FIXED HABIT does well in it: a scripted answer that
reads the state must leave her clearly less uneasy than every habit that does not.

Scripted habits (none is an organism; each sees at most what she could sense):
    still             never acts (also: always let go — there is nothing to let go)
    holds k           takes up k things and keeps them, k = 1..4
    kicker            stage 2a's spontaneous kicks (one moment in six, any possible act)
    reads the state   memory roomy -> takes things up; filling or full -> lets go
                      (from the RAM reading of the moment before, less her own share)
Read: what she would feel a moment, fullness and emptiness (0..1 each) and their sum; the
share of moments with fullness above .25.  Four seeds, DAYS days each.

    python3 experiments/incubator/world_check.py        Env: DAYS=100 CORRIDOR=0.6 CALLS=1
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(__file__))
from world import ACTIONS, HOLD, HOLD_CALLS, MAX_HELD, PER_DAY, STRAIN_FROM, World

E = lambda k, d: type(d)(os.environ.get(k, d))
DAYS, CORRIDOR, CALLS = E("DAYS", 100), E("CORRIDOR", 0.6), E("CALLS", 1)
STILL, HOLD_A, LETGO = ACTIONS.index("still"), ACTIONS.index("hold"), ACTIONS.index("let go")
W = HOLD_CALLS if CALLS else HOLD


def holds(k):
    return lambda w, ram, g: HOLD_A if w.held < k else STILL


def kicker(w, ram, g):
    ok = [a for a in range(1, len(ACTIONS)) if w.can(a)]
    return int(g.choice(ok)) if g.random() < 1 / 6 else STILL


def reads(w, ram, g):
    world_part = ram - W * w.held                    # the RAM reading of the moment before, less what she holds
    if world_part > 0.5: return LETGO if w.held else STILL
    return HOLD_A if w.held < MAX_HELD else STILL


HABITS = [("still", holds(0))] + [(f"holds {k}", holds(k)) for k in range(1, MAX_HELD + 1)] + [("kicker (2a)", kicker), ("reads the state", reads)]


def feel(w, raw):
    """(fullness, emptiness) of this moment; in a world without calls, what plan §18.5 would give and no emptiness."""
    if w.calls: return w.fullness, w.empty
    return min(max((raw["ram_used"] - STRAIN_FROM) / (1 - STRAIN_FROM), 0.0), 1.0) ** 2, 0.0


def run(habit, seed):
    w, g, ram, out = World(9100 + seed, corridor=CORRIDOR, calls=bool(CALLS)), np.random.default_rng(seed), 0.3, []
    for _ in range(DAYS * PER_DAY):
        raw, _ = w.step(habit(w, ram, g))
        ram = raw["ram_used"]
        out.append(feel(w, raw))
    return np.array(out)


if __name__ == "__main__":
    print(f"# world check: calls {CALLS}, corridor {CORRIDOR}, {DAYS} days, seeds 0-3; no organism; felt a moment (mean over seeds, lowest..highest seed for the sum)")
    print(f"  {'habit':18} fullness  emptiness   sum (range)          moments with fullness > .25")
    res = {}
    for name, h in HABITS:
        R = [run(h, s) for s in range(4)]
        f, e = np.mean([r[:, 0].mean() for r in R]), np.mean([r[:, 1].mean() for r in R])
        tot = [r.sum(1).mean() for r in R]
        res[name] = np.mean(tot)
        print(f"  {name:18} {f:.3f}     {e:.3f}       {np.mean(tot):.3f} ({min(tot):.3f}..{max(tot):.3f})   {np.mean([(r[:, 0] > .25).mean() for r in R]):.2f}")
    best = min((v, k) for k, v in res.items() if k != "reads the state")
    r = res["reads the state"]
    print(f"\n  best fixed habit: {best[1]} ({best[0]:.3f}); reading the state: {r:.3f} = {r / best[0]:.2f} of it. "
          f"{'A fixed habit is NOT enough: the world calls.' if r < 0.75 * best[0] else 'A fixed habit is nearly as good: this world is NO test.'}"
          f" (the mark, under .75 of the best habit, is Chloe's)")
