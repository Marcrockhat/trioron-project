"""The inner ledger tried on copies, and Rocky's three expectations of it checked (plan §23).

Rocky s074: "any interaction of you in her early stages should rise her Numa because it should
be exciting and new for her.  Any prolonged silence should raise Mima and any boring
repetition should discounted the gained Numa."

Three copies of Xofie's fetal day-70 body live DAYS days each, one day at a time through the
ordinary drivers; after every day the inner ledger (inner.py) is read beside the copy.
Nothing reads the ledger back: this is a measurement, not yet her unease.
    talk     birth as built with the rich wordings: 24 exchanges a day (birth.py)
    repeat   birth, but every exchange is one and the same wording (birth.py REPEAT=1)
    silent   nobody addresses her: the fetal stage goes on (fetal.py)
The standing set: SET0 moments of her fetal days 41-70 (the same in every arm), and PER_DAY
of each day she lives in the arm.

    python3 experiments/incubator/inner_trial.py talk|repeat|silent      Env: DAYS=15 SET0=300 PER=24
"""
from __future__ import annotations
import os, shutil, sys
ARM = sys.argv[1]
ROOT = "outputs/incubator"
HOME = f"{ROOT}/copies/xofie70_inner_{ARM}"
os.environ["VEE_HOME"] = HOME
os.environ.setdefault("MATERIAL", "_rich"); os.environ.setdefault("NAME", "Xofie")
if ARM == "repeat": os.environ["REPEAT"] = "1"
if not os.path.exists(f"{HOME}/body.pt"):               # a copy of her fetal day-70 body; she herself is only read
    os.makedirs(HOME, exist_ok=True)
    shutil.copy(f"{ROOT}/xofie/body_fetal_gate_day70.pt", f"{HOME}/body.pt")
    for f in ("sense.pt", "embryo_values.json", "fetal_log.pt"): shutil.copy(f"{ROOT}/xofie/{f}", f"{HOME}/{f}")
    open(f"{HOME}/stage", "w").write("fetal\n" if ARM == "silent" else "birth\n")
import torch
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(__file__))
import vee_body as vb
import fetal as F
import birth as B
from inner import Inner, ORGANS

DAYS, SET0, PER = (int(os.environ.get(k, d)) for k, d in (("DAYS", 15), ("SET0", 300), ("PER", 24)))
LED = f"{HOME}/inner_ledger.pt"

if __name__ == "__main__":
    ambient = vb.language_sense()(vb.wiki_states())
    g = torch.Generator().manual_seed(74)
    if os.path.exists(LED):
        led = torch.load(LED, weights_only=False)
    else:
        past = torch.cat(torch.load(f"{HOME}/fetal_log.pt", weights_only=False)["X"][-30:])
        led = Inner(past[torch.randperm(len(past), generator=g)[:SET0]])
        led.read(vb.Body.load())                          # day 0: as she is before the arm begins
        print(f"# inner trial, arm '{ARM}': a copy of her fetal day-70 body; standing set {SET0} moments of fetal days 41-70 + {PER} of each day lived; "
              f"a gained distinction rests {led.rest} days; one copy, seed 0", flush=True)
    B.DAY_BUDGET = F.DAY_BUDGET = 1500.0
    first_fetal = vb.Body.load().extra["fetal_day"] if ARM == "silent" else 0
    for d in range(len(led.rows), DAYS + 1):
        if ARM == "silent": F.DAYS = first_fetal + 1; F.live(ambient); first_fetal += 1
        else: B.DAYS = d; B.live(ambient)
        log = torch.load(F.LOG if ARM == "silent" else B.LOG, weights_only=False)
        X = log["X"][-1]
        led.add(X[torch.randperm(len(X), generator=g)[:PER]])
        row = led.read(vb.Body.load())
        torch.save(led, LED + ".tmp"); os.replace(LED + ".tmp", LED)
        f = lambda r, k: "  ".join(f"{n} {r.get(k + n, '-'):>5}" for n in ("gained", "lost", "numa", "mima"))
        for k in ORGANS:
            print(f"    inner day {d:2} {k:4}: all moments  {f(row[k], '')}   | moments from before  {f(row[k], 'old_')}   | classes used {row[k]['classes_used']}", flush=True)
