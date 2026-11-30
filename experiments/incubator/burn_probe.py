"""How much of a gate reading is luck?  (s074, plan 24; throwaway bodies under copies/ only.)
The embryo driver, unchanged, except that BURN random numbers are drawn once before the body's
first sitting.  The organs learn one after another from one shared random stream, so this
alone changes what every organ becomes, on identical inputs.

    VEE_HOME=outputs/incubator/copies/<name> BURN=1 CORRIDOR=0.6 BLUR=2 NOISE_CH=140 python3 experiments/incubator/burn_probe.py live|gate
"""
import os, sys, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "experiments/incubator")
import embryo as Em, vee_body as vb
assert "/copies/" in vb.HOME
k = int(os.environ["BURN"]); done = [False]; orig = vb.Body.live
def live(self, X, labels=None):
    if not done[0] and self.moments == 0: torch.rand(k); done[0] = True
    return orig(self, X, labels)
vb.Body.live = live
amb = vb.language_sense()(vb.wiki_states())
getattr(Em, sys.argv[1])(amb)
