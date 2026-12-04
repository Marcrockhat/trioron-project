"""The top-two reading on phasecytes that have LIVED (Rocky s079: "Can you try with
some of trained phasecytes and can you check on what column size this pahsecytes was
trained?").  Read-only: a throwaway day-70 copy is loaded and read, nothing is saved,
nothing is deposited.  Per organ: columns she reads (continuous / discrete lines /
grown cells), classes, the largest margin one moment can have (sqrt(2 x columns)), and
the states of the reading on the last moments she lived.

    VEE_HOME=outputs/incubator/copies/call_s0_court python3 experiments/progenitor/reading_bodies.py
"""
from __future__ import annotations
import math, os, sys
import torch
sys.path.insert(0, os.getcwd())
sys.path.insert(0, "experiments/incubator")
import vee_body as vb
import fetal as F
from trioron.pcll import read_moments

LAST = int(os.environ.get("LAST", 2000))

if __name__ == "__main__":
    body = vb.Body.load()
    F.own_channel(body)
    X = torch.cat(torch.load(F.LOG, weights_only=False)["X"])
    name = os.path.basename(os.path.normpath(vb.HOME))
    print(f"# {name}: seed {body.seed}, {len(X)} fetal moments on file; the last {LAST} read")
    print("organ | columns | classes | band | empty/frustrated/resolved | gap median, 10th, 90th")
    for k, leaf in body.organs().items():
        m = leaf.mixed
        P = body.seen(k, body.part(k, X))[-LAST:]
        for band in ("noise", "spread"):
            r = read_moments(m, P, band=band)
            sh = "/".join(f"{float((r.state == s).float().mean()):.2f}" for s in range(3))
            g = r.gap[torch.isfinite(r.gap)]
            print(f"{k} | {m.templates().shape[1]} | {len(m.classes)} | {band} | {sh} | {float(g.median()):.2f}, {float(g.quantile(.1)):.2f}, {float(g.quantile(.9)):.2f}", flush=True)
