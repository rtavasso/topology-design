# EXACT checks (no training) of tests/test_binding.py's constructions, with the margin SELF and the bids varied. Reviewer's scratch.
import torch, sys
sys.dont_write_bytecode = True
import worlds as Wd
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
C = dict(Wd.DEF, task="select"); P, D, N = C["P"], C["d"], C["n"]
LAM = 2e3; OFF = 6 * LAM
T = Wd.Teacher(C); tr, te = Wd.sample_worlds(P, C["cover"], 0)
x0 = torch.randn(1, 512, D, generator=torch.Generator().manual_seed(3))
TR = torch.zeros(P, P)
for a, b in tr.tolist(): TR[a, b] = TR[b, a] = 1.0

def upset(s, b):
    """[M,B,P] 0/1: primitives that dominate b through a chain of TRAINED comparisons at this state (b included)."""
    Dm = ((s[..., :, None] > s[..., None, :]) & (TR > 0)).double()      # i beats j, pair trained
    R = Dm.clone()
    for _ in range(P - 2): R = ((R + R @ Dm) > 0).double()
    up = R[..., :, b].clone(); up[..., b] = 1.0
    return up

def run(worlds, gate, u, beta=None, lam=LAM, bump=None):
    x = x0.expand(len(worlds), -1, -1); h = x
    for _ in range(N):
        f = torch.tanh(torch.einsum("pij,mbj->mbpi", T.A, h)); s = h @ T.w.T
        bid = lam * s + (0 if beta is None else beta)
        if bump is not None: bid = bid + bump[1] * upset(s, bump[0])    # state-dependent, per-primitive change of the bids
        ua, ub = u[:, worlds[:, 0]].T[:, None, :], u[:, worlds[:, 1]].T[:, None, :]
        if gate == "pooled": g = torch.softmax(ua + ub + bid, -1)
        else:
            la, lb = torch.softmax(ua, -1), torch.softmax(ub, -1)
            if gate == "item":
                share = torch.softmax(torch.stack([(la * bid).sum(-1), (lb * bid).sum(-1)], -1), -1); g = share[..., :1] * la + share[..., 1:] * lb
            else: g = torch.softmax(torch.log(la + lb) + bid, -1)
        h = h + T.eps * (g[..., None] * f).sum(2)
    tgt = T.run(worlds, x, N)
    return ((h - tgt) ** 2).sum((1, 2)) / ((tgt - x) ** 2).sum((1, 2))

print("== 1. B1 (pooled gate): two-sided as in the test, raise only, lower only; margin SELF varied. OFF = %g, bids span about +-%g" % (OFF, LAM * (x0 @ T.w.T).abs().max().item()))
for SELF in (1e6, 1e5, 4e4, 2e4, 1.2e4):
    u0 = SELF * torch.eye(P); s0, h0 = run(tr, "pooled", u0), run(te, "pooled", u0)
    row = []
    for name, up_, dn_ in (("both", OFF, OFF), ("raise u[a,b]", OFF, 0), ("lower u[b,a]", 0, OFF)):
        dtr, held = 0.0, []
        for i, (a, b) in enumerate(te.tolist()):
            u = u0.clone(); u[a, b] += up_; u[b, a] -= dn_
            dtr = max(dtr, (run(tr, "pooled", u) - s0).abs().max().item()); held.append(run(te, "pooled", u)[i].item())
        row.append("%s: trained change %.1e, held-out %.2f-%.2f" % (name, dtr, min(held), max(held)))
    print("SELF %-7g ideal seen max %.1e | " % (SELF, s0.max().item()) + " | ".join(row))

print("== 2. normalised gates with SOFT loads: is a cross-term change seen by trained worlds?  (u0 = S*I, perturbation +-6 in load logits)")
for gate in ("item", "norm"):
    for S in (1e6, 12.0, 8.0):
        u0 = S * torch.eye(P); s0, h0 = run(tr, gate, u0), run(te, gate, u0)
        dtr, dhe = [], []
        for i, (a, b) in enumerate(te.tolist()):
            u = u0.clone(); u[a, b] += 6; u[b, a] -= 6
            dtr.append((run(tr, gate, u) - s0).abs().max().item()); dhe.append(abs(run(te, gate, u)[i].item() - h0[i].item()))
        print("%-5s S %-7g ideal seen max %.1e held max %.1e | change: trained worlds max %.1e..%.1e, the held-out world %.1e..%.1e" % (gate, S, s0.max().item(), h0.max().item(), min(dtr), max(dtr), min(dhe), max(dhe)))

print("== 3. B3: bids that are NOT of the teacher's form. Add a large constant to every primitive that dominates b through trained comparisons at the current state.")
u0 = 1e6 * torch.eye(P)
for gate in ("item", "norm"):
    s0, h0 = run(tr, gate, u0), run(te, gate, u0)
    for i, (a, b) in enumerate(te.tolist()):
        for tgt_ in (b, a):
            e_tr = run(tr, gate, u0, bump=(tgt_, 50 * LAM)); e_te = run(te, gate, u0, bump=(tgt_, 50 * LAM))
            print("%-5s held-out world (%d,%d), raise up-set of %d: trained worlds max error %.1e (ideal %.1e), this held-out world %.3f, other held-out worlds max %.3f" % (gate, a, b, tgt_, e_tr.max().item(), s0.max().item(), e_te[i].item(), torch.cat([e_te[:i], e_te[i+1:]]).max().item()))
    if gate == "item":
        T.trained = TR; x = x0.expand(len(te), -1, -1)
        print("   share of first-pass decisions in each held-out world forced by trained chains:", [round(v, 2) for v in T.determined(te, x).double().mean(1).tolist()])
