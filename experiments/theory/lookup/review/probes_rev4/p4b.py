# ONE-SEED PROBE (reviewer) of stage 4: `sum` without bids, evidence items, train on primitives 0-4, then add primitive 5.
import sys, time, json, math, itertools, torch
import worlds as Wd
torch.set_num_threads(1)
arm, steps = sys.argv[1], int(sys.argv[2])
t0 = time.time()
c = dict(Wd.DEF, task="sum"); d, K, w, mv, n, m = c["d"], 8, 16, 8, c["n"], 2
T = Wd.Teacher(c); eps = Wd.EPS["sum"]
old = torch.tensor(list(itertools.combinations(range(5), 2))); new = torch.tensor([[p, 5] for p in range(5)])
g0 = torch.Generator().manual_seed(1000)
rn = lambda *s: torch.randn(*s, generator=g0)
p = dict(Bs=rn(K, w, d) / d ** 0.5, Vs=0.1 * rn(K, d, w) / w ** 0.5)
if arm == "match": p.update(logtau=torch.zeros(()), c=torch.ones(()))
else: p.update(W1=rn(32, 2 * d) / (2 * d) ** 0.5, b1=torch.zeros(32), W2=rn(mv, 32) / 32 ** 0.5, G=0.1 * rn(K, mv))
p = {k: v.requires_grad_(True) for k, v in p.items()}

def blocks(P, x):                                                       # [..., d] -> [..., K, d]
    return torch.einsum("kiw,...kw->...ki", P["Vs"], torch.tanh(torch.einsum("kwj,...j->...kw", P["Bs"], x)))
def demos(ws, B, gen, scale=1.0):
    x = scale * torch.randn(len(ws), B, 2, m, d, generator=gen)
    return x, torch.tanh(torch.einsum("mtij,mbtnj->mbtni", T.A[ws], x))
def code(P, x, y):
    return (torch.tanh(torch.cat([x, y], -1) @ P["W1"].T + P["b1"]) @ P["W2"].T).mean(-2)      # [M,B,2,mv]
def load(P, dm):
    x, y = dm
    if arm == "match":
        f = blocks(P, x)                                                 # [M,B,2,m,K,d]
        return torch.softmax(-((P["c"] * f - y[..., None, :]) ** 2).sum(-1).mean(-2) / P["logtau"].exp(), -1)
    return torch.softmax(code(P, x, y) @ P["G"].T, -1)                   # [M,B,2,K]
def forward(P, ws, x, dm):
    a = load(P, dm); g = a.sum(2); h = x
    for _ in range(n):
        h = h + eps * (g[..., None] * blocks(P, h)).sum(2)
    return h, a
def ev(P, ws, tag, scale=1.0):
    gg = torch.Generator().manual_seed(777 + tag)
    x = torch.randn(len(ws), 256, d, generator=gg); dm = demos(ws, 256, gg, scale)
    with torch.no_grad():
        h, a = forward(P, ws, x, dm)
        return Wd.err(h, T.run(ws, x, n), x).item(), a

opt = torch.optim.AdamW(list(p.values()), lr=0.01, weight_decay=0.0); g = torch.Generator().manual_seed(5000)
for it in range(steps):
    for gr in opt.param_groups: gr["lr"] = 0.01 * 0.5 * (1 + math.cos(math.pi * it / steps))
    x = torch.randn(len(old), 24, d, generator=g); dm = demos(old, 24, g)
    loss = Wd.err(forward(p, old, x, dm)[0], T.run(old, x, n), x)
    opt.zero_grad(); loss.backward(); opt.step()
res = dict(arm=arm, steps=steps, train_secs=round(time.time() - t0, 1))
res["old_before"] = ev(p, old, 0)[0]; res["old_before_x2"] = ev(p, old, 0, 2.0)[0]
# which primitive does each block compute
with torch.no_grad():
    xx = torch.randn(4000, d, generator=torch.Generator().manual_seed(1)); f = blocks(p, xx); t = torch.tanh(torch.einsum("pij,nj->npi", T.A, xx))
    bp = []
    for k in range(K):
        r = [(((((f[:, k] * t[:, q]).sum() / (f[:, k] ** 2).sum().clamp_min(1e-12)) * f[:, k] - t[:, q]) ** 2).sum() / (t[:, q] ** 2).sum()).item() for q in range(6)]
        bp.append((min(range(6), key=lambda q: r[q]), round(min(r), 3)))
    res["block_prim_rel"] = bp
# ---- adaptation data: N demonstrations of primitive 5 alone ----
N = 256; ga = torch.Generator().manual_seed(31)
xa = torch.randn(N, d, generator=ga); ya = torch.tanh(xa @ T.A[5].T)
nb = dict(B=(torch.randn(w, d, generator=ga) / d ** 0.5).requires_grad_(True), V=(0.1 * torch.randn(d, w, generator=ga) / w ** 0.5).requires_grad_(True))
o2 = torch.optim.Adam(list(nb.values()), lr=0.01)
for it in range(3000):
    l = ((torch.tanh(xa @ nb["B"].T) @ nb["V"].T - ya) ** 2).mean(); o2.zero_grad(); l.backward(); o2.step()
with torch.no_grad():
    res["new_block_rel_err_fresh"] = ((((torch.tanh(xx @ nb["B"].T) @ nb["V"].T) - t[:, 5]) ** 2).sum() / (t[:, 5] ** 2).sum()).item()
P2 = {k: v.detach() for k, v in p.items()}
P2["Bs"] = torch.cat([P2["Bs"], nb["B"].detach()[None]]); P2["Vs"] = torch.cat([P2["Vs"], nb["V"].detach()[None]])
def report(P, name):
    eo, ao = ev(P, old, 0); en, an = ev(P, new, 5); en2, an2 = ev(P, new, 5, 2.0)
    res[name] = dict(new_world=en, old_world=eo, new_world_x2=en2,
                     new_item_on_new_block=round((an[:, :, 1].argmax(-1) == K).double().mean().item(), 4),
                     new_item_load_on_new_block=round(an[:, :, 1, K].mean().item(), 4),
                     old_item_stolen=round((ao.argmax(-1) == K).double().mean().item(), 4),
                     old_item_load_on_new_block=round(ao[..., K].mean().item(), 4))
if arm == "match":
    report(P2, "match_new_block_only")
else:
    def codes6(B, gen, scale=1.0):                                       # codes of items built from the N adaptation demos (pairs of them)
        i = torch.randint(0, N, (B, m), generator=gen); return code(P2, xa[i][None, :, None], ya[i][None, :, None])[0, :, 0]   # [B, mv]
    gk = torch.Generator().manual_seed(7)
    with torch.no_grad():
        c6 = codes6(2000, gk)
        # replay from the bank's own blocks: items (x, f_k(x)) for each stored block k -> codes -> old loads
        xr = torch.randn(K, 500, m, d, generator=gk); yr = torch.stack([blocks(P2, xr[k])[..., k, :] for k in range(K)])
        cr = code(P2, xr, yr).reshape(-1, mv); old_logits = cr @ P2["G"].T
    # (a) prototype: no training. key = mean code, scaled so its own demos get the mean top logit that replayed items get
    mc = c6.mean(0); key = mc * (old_logits.max(-1).values.mean() / (c6 @ mc).mean())
    Pa = dict(P2); Pa["G"] = torch.cat([P2["G"], key[None]]); report(Pa, "enc_prototype_key_no_training")
    # (b) positives only (the design as I read it): maximise the new block's load on primitive-5 evidence
    for name, use_replay in (("enc_key_positives_only", False), ("enc_key_with_replay_from_blocks", True)):
        k_ = torch.zeros(mv, requires_grad=True); o3 = torch.optim.Adam([k_], lr=0.03)
        for it in range(500):
            lg = torch.cat([c6 @ P2["G"].T, (c6 @ k_)[:, None]], -1); l = -torch.log_softmax(lg, -1)[:, K].mean()
            if use_replay:
                lr_ = torch.cat([old_logits, (cr @ k_)[:, None]], -1); l = l - torch.log(1 - torch.softmax(lr_, -1)[:, K] + 1e-9).mean()
            o3.zero_grad(); l.backward(); o3.step()
        Pb = dict(P2); Pb["G"] = torch.cat([P2["G"], k_.detach()[None]]); report(Pb, name)

if arm == "enc":
    with torch.no_grad():
        gz = torch.Generator().manual_seed(99)
        def feats(x, y):                                                 # x,y [..., m, d] -> code [.., mv], hidden mean [.., 32]
            hdn = torch.tanh(torch.cat([x, y], -1) @ P2["W1"].T + P2["b1"]); return (hdn @ P2["W2"].T).mean(-2), hdn.mean(-2)
        good = {}
        for k, (q, r) in enumerate(bp):
            if r < 0.05 and q not in good: good[q] = k
        means = {}
        for q, k in good.items():                                        # class means of OLD primitives from replay of the stored blocks
            xr_ = torch.randn(1000, m, d, generator=gz); means[q] = feats(xr_, blocks(P2, xr_)[..., k, :])
        i = torch.randint(0, N, (1000, m), generator=gz); means[5] = feats(xa[i], ya[i])   # new class from the adaptation demos
        out = {}
        for fi, nm in ((0, "code8"), (1, "hidden32")):
            mu = torch.stack([means[q][fi].mean(0) for q in sorted(means)]); labs = sorted(means)
            acc = {}
            for q in range(6):
                xt = torch.randn(2000, m, d, generator=gz); ft = feats(xt, torch.tanh(xt @ T.A[q].T))[fi]
                pred = torch.cdist(ft, mu).argmin(-1); acc[q] = round((pred == labs.index(q)).double().mean().item(), 3) if q in labs else None
                if q != 5: acc[str(q) + "_to_new"] = round((pred == labs.index(5)).double().mean().item(), 3)
            out[nm] = acc
        res["nearest_class_mean"] = out; res["primitives_with_block"] = sorted(good)
res["secs"] = round(time.time() - t0, 1)
print(json.dumps({k: res[k] for k in ("nearest_class_mean", "primitives_with_block", "old_before", "secs") if k in res})); open("p4_results.jsonl", "a").write(json.dumps(res) + "\n")
