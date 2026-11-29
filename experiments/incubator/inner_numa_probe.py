"""Can Numa and Mima be read from her internal state alone?  Read-only, on saved bodies.

Rocky s074: "i think there's internal state that can be calculated to calculate the mima and
numa", and division is NOT to be decided by them ("it will be a loop").  Until now Numa and
Mima exist only in the birth exchanges, counted by the driver from the matron's replies.

A candidate that needs no matron, no label and no hidden state: her own DISTINCTIONS.  The
same moments are shown to every saved body of one copy (no learning).  For each pair of
moments she either puts them in one class (together) or not (apart).
  a distinction gained   together at one reading, apart at the next
  Numa                   gained, and still apart at the reading after (it stayed on re-test)
  Mima                   gained, and together again at the reading after (it went away)
  lost                   apart at one reading, together at the next (something she told apart, no longer)
Checked against what only the gate knows (the hidden world): is a lost distinction a real
one (the two moments differ in a hidden state), and does the count follow the fall of the
"memory full" row that was traced in plan 16.8 (.92 .91 .91 .90 .88 .82 at days 15..90)?
Control: a k-means on the same sharp numbers has no history; beside her, the same counts for
pairs taken at random (what share of all pairs is real).

Bodies: her fetal day-70 body (day 0) and the ``xofie70_birth_gated`` copy at days 15..90.
The moments: the fetal gate's 5 unseen days (480 moments, elsewhere from the third day).

    python3 experiments/incubator/inner_numa_probe.py      Env: ORGAN=soma
"""
from __future__ import annotations
import gc, os, sys
import torch
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("VEE_HOME", "outputs/incubator/copies/xofie70_birth_gated")
import vee_body as vb
import fetal as F
from world import HIDDEN

ORGAN = os.environ.get("ORGAN", "soma")
BODIES = [(0, f"{vb.OUT}/xofie/body_fetal_gate_day70.pt")] + [(d, f"{vb.HOME}/body_day{d}.pt") for d in (15, 30, 45, 60, 75, 90)]

if __name__ == "__main__":
    cls, Xp, Hp = {}, None, None
    for d, path in BODIES:
        body = torch.load(path, weights_only=False)
        if Xp is None:
            F.own_channel(body); F.CORRIDOR = body.extra["world"].corridor
            Xp, Hp = F.probe(vb.language_sense()(vb.wiki_states()), body.seed)[:2]
        cls[d] = body.read(Xp, ORGAN)[0]
        print(f"  day {d:2}: {len(body.organs()[ORGAN].mixed.classes)} classes, {cls[d].unique().numel()} used by the {len(Xp)} moments", flush=True)
        del body; gc.collect()
    n = len(Xp)
    up = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
    tog = {d: (c[:, None] == c[None])[up] for d, c in cls.items()}
    differ = {h: (Hp[:, j][:, None] != Hp[:, j][None])[up] for j, h in enumerate(HIDDEN)}
    real = differ["busy"] | differ["full"] | differ["elsewhere"] | differ["window"]
    days = [d for d, _ in BODIES]
    f = lambda m: m.float().mean().item() if m.any() or len(m) else float("nan")
    print(f"\n# inner Numa / Mima from her own distinctions ({ORGAN}); {int(up.sum())} pairs of {n} unseen moments; read-only; one copy, seed 0")
    print(f"# of all pairs: differ in a hidden state (busy, full, elsewhere or window) {real.float().mean():.2f}; differ in memory full {differ['full'].float().mean():.2f}")
    print("\n  reading   together   pairs that differ in memory full but are together (what the gate would call lost)")
    for d in days:
        print(f"  day {d:2}    {tog[d].float().mean():.3f}     {(tog[d] & differ['full']).sum().item():6}  ({f(tog[d][differ['full']]):.3f} of such pairs)")
    print("\n  between readings        lost (apart -> together)   of them real / differ in full      gained (together -> apart)   of them real")
    for a, b in zip(days, days[1:]):
        lost, gained = ~tog[a] & tog[b], tog[a] & ~tog[b]
        print(f"  day {a:2} -> {b:2}           {int(lost.sum()):6}                     {f(real[lost]):.2f} / {f(differ['full'][lost]):.2f}                  {int(gained.sum()):6}                 {f(real[gained]):.2f}")
    print("\n  gained at, re-tested at     Numa (stayed apart)   Mima (together again)   Mima share   | Numa real   Mima real")
    for a, b, c in zip(days, days[1:], days[2:]):
        gained = tog[a] & ~tog[b]
        numa, mima = gained & ~tog[c], gained & tog[c]
        print(f"  day {b:2}, day {c:2}              {int(numa.sum()):6}               {int(mima.sum()):6}              {mima.sum().item() / max(int(gained.sum()), 1):.2f}       |   {f(real[numa]):.2f}        {f(real[mima]):.2f}")
