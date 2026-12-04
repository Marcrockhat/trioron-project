"""Logic by routing — the first trial of docs/design/phasecyte_router.md (draft:
docs/design/router_drafts/logic_s078.md; Rocky s079: "Yes, go ahead." on its defaults).
A toy phasecyte leaf; no organism is involved.

A problem: a start value on a ring of 5 and a program of operations. She does not
compute: at every moment she reads a row of statements and her class's NAME is the act:
FETCH (the harness reads the next operation), an expert (a table), ANSWER, UNKNOWN.
The harness carries the act out and writes the result back into her row.

Row, 21 columns, each one statement (+.5 holds, -.5 does not, 0 nothing there):
  value held 0..4 | operation waiting 1..6 | program ended | her last act (8) | it was refused

Taught as a stream: she picks; the matron says yes or no. Yes -> the row is deposited
with the act's name. No -> deposited without a name, and she picks again (her second
class first; an act refused at this step is not repeated). A class with no name acts
at random among the untried.  Operation 5 has no expert: UNKNOWN is the taught reply.
OPEN PART: operation 6 and its expert arrive after phase 1; nothing is retrained.

Controls live the SAME loop on the same programs with the same yes / no:
  mean   nearest running mean of the rows named for each act
  lsq    least squares, one act against the rest, refitted at every sitting
  random / oracle
Run from repo root:  python3 experiments/progenitor/router_logic.py     Env: SEEDS=4
"""
from __future__ import annotations
import os, sys, time
import torch
sys.path.insert(0, os.getcwd())
from trioron.pcll import PhasecyteLeaf, read_moments
from trioron.pcll.reading import FRUSTRATED_M

SEEDS = int(os.environ.get("SEEDS", 4))
SIT = 48
ACTS = ["FETCH", "E1", "E2", "E3", "E4", "E6", "ANSWER", "UNKNOWN"]
FETCH, ANSWER, UNKNOWN = 0, 6, 7
EXPERT = {1: 1, 2: 2, 3: 3, 4: 4, 6: 5}                     # operation -> act
OPS = {1: lambda v: (v + 1) % 5, 2: lambda v: (v + 2) % 5, 3: lambda v: (2 * v) % 5,
       4: lambda v: (-v) % 5, 6: lambda v: (v + 3) % 5}
W = 5 + 6 + 1 + 8 + 1


class Chain:
    """One problem being worked: the state the harness holds for her."""
    def __init__(self, v0, prog):
        self.v, self.prog, self.i, self.op, self.last, self.refused = v0, prog, 0, 0, -1, False
        self.done = self.ok = False

    def ended(self): return self.op == 0 and self.i >= len(self.prog)

    def row(self):
        x = torch.zeros(W)
        x[:5] = -0.5; x[self.v] = 0.5
        if self.op: x[5:11] = -0.5; x[5 + self.op - 1] = 0.5
        x[11] = 0.5 if self.ended() else -0.5
        if self.last >= 0: x[12:20] = -0.5; x[12 + self.last] = 0.5
        x[20] = 0.5 if self.refused else -0.5
        return x

    def right(self):
        if self.ended(): return ANSWER
        if self.op == 0: return FETCH
        return EXPERT.get(self.op, UNKNOWN)

    def do(self, act):
        """Carry out an act that was right (teaching) or simply chosen (test)."""
        good = act == self.right()
        if act == FETCH:
            if self.i < len(self.prog): self.op = self.prog[self.i]; self.i += 1
        elif act in (ANSWER, UNKNOWN):
            self.done, self.ok = True, good and getattr(self, "clean", True)
        else:
            self.v = OPS[{v: k for k, v in EXPERT.items()}[act]](self.v); self.op = 0
        if not good: self.clean = False
        self.last, self.refused = act, False
        return good


def programs(g, n, ops, lengths):
    out = []
    for _ in range(n):
        L = lengths[int(torch.randint(0, len(lengths), (1,), generator=g))]
        out.append((int(torch.randint(0, 5, (1,), generator=g)),
                    [ops[int(torch.randint(0, len(ops), (1,), generator=g))] for _ in range(L)]))
    return out


# ── the minds ────────────────────────────────────────────────────────────
class Her:
    def __init__(self, pool, seed):
        self.leaf = PhasecyteLeaf(lambda x: x, pool, seed, 0, window=SIT, class_cap=None,
                                  manifold=False, composer=False, verbose=False)
        self.X, self.L, self.frus = [], [], []
        self._names()

    def _names(self): self.names = self.leaf.member_names() if self.leaf.mixed.bufs else None

    def order(self, x):
        if self.names is None:                     # before her first sitting she has no class
            self.frus.append(False); return []
        r = read_moments(self.leaf.mixed, x[None])
        self.frus.append(int(r.state) == FRUSTRATED_M)
        a = [int(self.names[int(r.top)])]
        if int(r.second) >= 0: a.append(int(self.names[int(r.second)]))
        return [k for k in a if k >= 0]

    def learn(self, x, label):
        self.X.append(x); self.L.append(None if label is None else f"c{label}")
        if len(self.X) == SIT:
            self.leaf.observe(torch.stack(self.X), self.L); self.X, self.L = [], []
            self._names()


class Mean:
    def __init__(self, *_): self.s, self.n, self.frus = torch.zeros(len(ACTS), W), torch.zeros(len(ACTS)), []
    def order(self, x):
        k = (self.n > 0).nonzero().flatten()
        if not len(k): return []
        d = ((self.s[k] / self.n[k, None]) - x).norm(dim=1)
        return k[d.argsort()][:2].tolist()
    def learn(self, x, label):
        if label is not None: self.s[label] += x; self.n[label] += 1


class Lsq:
    def __init__(self, *_): self.X, self.Y, self.Wt, self.t, self.frus = [], [], None, 0, []
    def order(self, x):
        if self.Wt is None: return []
        s = torch.cat([x, torch.ones(1)]) @ self.Wt
        return [k for k in s.argsort(descending=True)[:2].tolist() if self.seen[k]]
    def learn(self, x, label):
        self.t += 1
        if label is not None: self.X.append(torch.cat([x, torch.ones(1)])); self.Y.append(label)
        if self.t % SIT == 0 and self.X:
            A = torch.stack(self.X); Y = torch.nn.functional.one_hot(torch.tensor(self.Y), len(ACTS)).float()
            self.Wt = torch.linalg.lstsq(A, Y, rcond=None, driver="gelsd").solution
            self.seen = Y.sum(0) > 0


class Rand:
    frus = []
    def __init__(self, *_): pass
    def order(self, x): return []
    def learn(self, x, label): pass


class Oracle(Rand):
    def order(self, x): return [self.c.right()]


# ── the loop ─────────────────────────────────────────────────────────────
def teach(mind, progs, g, acts, log=None):
    """The matron at every step. Returns share of steps right at the FIRST pick."""
    first = n = 0
    for v0, prog in progs:
        c = Chain(v0, prog); mind.c = c
        while not c.done:
            tried, k = [], 0
            while True:
                x = c.row()
                cand = [a for a in mind.order(x) if a not in tried and a in acts]
                if not cand:
                    rest = [a for a in acts if a not in tried]
                    cand = [rest[int(torch.randint(0, len(rest), (1,), generator=g))]]
                a = cand[0]
                if k == 0:
                    n += 1; first += a == c.right()
                    if log is not None and c.op == 6: log.append((a == c.right(), ACTS[a]))
                if a == c.right():
                    mind.learn(x, a); c.do(a); break
                mind.learn(x, None); tried.append(a); c.last, c.refused = a, True; k += 1
    return first / max(n, 1)


def test(mind, progs, g, acts):
    """No matron, nothing deposited: she acts on her first pick. Returns
    (steps right, chains right, share of her moments FRUSTRATED, wrong | frustrated, wrong | not)."""
    steps = right = chains = 0
    mind.frus = []; wrong = []
    for v0, prog in progs:
        c = Chain(v0, prog); mind.c = c
        for _ in range(2 * len(prog) + 4):
            cand = [a for a in mind.order(c.row())[:1] if a in acts]
            a = cand[0] if cand else acts[int(torch.randint(0, len(acts), (1,), generator=g))]
            steps += 1; ok = c.do(a); right += ok; wrong.append(not ok)
            if c.done: break
        chains += c.ok
    f = torch.tensor(mind.frus[:len(wrong)], dtype=torch.bool) if mind.frus else torch.zeros(len(wrong), dtype=torch.bool)
    w = torch.tensor(wrong)
    cond = lambda m: float(w[m].float().mean()) if bool(m.any()) else float("nan")
    return right / steps, chains / len(progs), float(f.float().mean()), cond(f), cond(~f)


def run(seed, kind):
    g = torch.Generator().manual_seed(1000 + seed)
    A1 = [FETCH, 1, 2, 3, 4, ANSWER, UNKNOWN]              # acts that exist in phase 1
    A2 = A1 + [5]
    waves = [programs(g, 150, [o], [1]) for o in (1, 2, 3, 4)]
    mixed = programs(g, 600, [1, 2, 3, 4, 5], [2, 3, 4])
    late = programs(g, 300, [1, 2, 3, 4, 5, 6], [2, 3, 4])
    t_old = programs(g, 400, [1, 2, 3, 4], [2, 3, 4])
    t_unk = [(v, p[:-1] + [5] if len(p) > 1 else [5]) for v, p in programs(g, 100, [1, 2, 3, 4], [2, 3, 4])]
    t_new = [(v, p[:1] + [6] + p[1:]) for v, p in programs(g, 200, [1, 2, 3, 4], [1, 2, 3])]
    t_w1 = waves[0][:100]
    # genesis pool: wave 1 worked by a random router (rows only)
    pool = []
    r = Rand(); r.learn = lambda x, l: pool.append(x)
    teach(r, waves[0] * 2, g, A1)
    mind = {"her": Her, "mean": Mean, "lsq": Lsq, "random": Rand, "oracle": Oracle}[kind](torch.stack(pool[:480]), seed)
    out = {"first1": [teach(mind, w, g, A1) for w in waves] + [teach(mind, mixed, g, A1)]}
    out["A_old"], out["A_unk"] = test(mind, t_old, g, A1), test(mind, t_unk, g, A1)
    out["A_new_before"] = test(mind, t_new, g, A2)
    log = []
    out["first2"] = teach(mind, late, g, A2, log)
    out["new_first20"] = sum(a for a, _ in log[:20]) / max(1, len(log[:20]))
    out["new_first_pick"] = log[0][1] if log else "-"
    out["B_old"], out["B_unk"], out["B_new"], out["B_w1"] = (test(mind, t, g, A2) for t in (t_old, t_unk, t_new, t_w1))
    if kind == "her":
        m = mind.leaf.mixed
        out["classes"] = len(m.classes); out["named"] = int((mind.names >= 0).sum())
        out["kinds"] = mind.leaf.sub.arena.receptor_levels[m.receptor_ids.long()].tolist()
    return out


if __name__ == "__main__":
    t0 = time.time()
    print("# logic by routing: ring of 5, programs of 2-4 operations; taught by yes/no at every step; seeds 0.." + str(SEEDS - 1))
    print("# test cells: steps right / chains right. A = after phase 1 (operations 1-5); B = after operation 6 arrived (300 programs more)")
    print("mind | seed | first pick right while taught: waves 1-4, mixed, late | A old | A with op 5 (UNKNOWN) | op 6 before taught | op 6: first pick, right in first 20 | B old | B op 5 | B op 6 | B first wave | classes, named")
    f2 = lambda t: f"{t[0]:.3f}/{t[1]:.3f}"
    for kind in ("her", "mean", "lsq", "random", "oracle"):
        for s in range(SEEDS):
            o = run(s, kind)
            print(f"{kind} | {s} | {', '.join(f'{x:.2f}' for x in o['first1'])}, {o['first2']:.2f} | {f2(o['A_old'])} | {f2(o['A_unk'])} | {f2(o['A_new_before'])} | {o['new_first_pick']}, {o['new_first20']:.2f} | {f2(o['B_old'])} | {f2(o['B_unk'])} | {f2(o['B_new'])} | {f2(o['B_w1'])} | {o.get('classes', '-')}, {o.get('named', '-')}", flush=True)
            if kind == "her":
                fr = lambda t: f"{t[2]:.2f} ({t[3]:.2f} / {t[4]:.2f})"
                print(f"    her FRUSTRATED share (wrong when frustrated / wrong when not): A old {fr(o['A_old'])}; A op 5 {fr(o['A_unk'])}; op 6 before {fr(o['A_new_before'])}; B old {fr(o['B_old'])}; B op 6 {fr(o['B_new'])}", flush=True)
    print(f"# {time.time() - t0:.0f} s")
