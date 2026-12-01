# ONE-SEED PROBE (reviewer). pooled gate (streams_self) / per-item (tok_streams) at different K on the names carrier.
import sys, time, json, torch
import worlds as Wd
torch.set_num_threads(1)

# reviewer's variant: POOLED gate over blocks (one softmax over K, as streams_self) but each item's load is normalised first
def _fwd(self, worlds, x, n, teacher=None, record=False):
    c, p = self.c, self.p
    h, gates = x, []
    self.pools, self.assign = [], None
    a = torch.softmax(p["E"][worlds] @ p["G"].T, -1)                    # [M, 2, K] per-item normalised loads
    base = torch.log(a.sum(1) + 1e-9)[:, None, :]                       # [M, 1, K]
    for _ in range(n):
        f = torch.einsum("kiw,mbkw->mbki", p["Vs"], torch.tanh(torch.einsum("kwj,mbj->mbkw", p["Bs"], h)))
        sc = torch.einsum("kq,mbkq->mbk", p["S2"], torch.tanh(torch.einsum("kqj,mbj->mbkq", p["S1"], h) + p["sb"]))
        g = torch.softmax(base + sc, -1)                                 # ONE softmax over blocks; no competition between items
        if record: gates.append(g.detach())
        h = h + self.eps * (g[..., None] * f).sum(2)
    return (h, gates) if record else h
Wd.Model.forward = _fwd
arm, task, K, lr, score = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
split = int(sys.argv[6]) if len(sys.argv) > 6 else 0
steps = int(sys.argv[7]) if len(sys.argv) > 7 else 4000
t0 = time.time()
out, S, T, tr, te = Wd.run(dict(arm=arm, task=task, K=K, lr=lr, score=score, split=split, steps=steps), 0, ret_model=True)
c = S.c; P = c["P"]
res = dict(variant="pooled_normalised_loads", arm=arm, task=task, K=K, lr=lr, score=score, split=split, nparams=out["nparams"], seen=out["seen"], held=out["held"], ref=out["ref"], secs=None)
with torch.no_grad():
    # block -> primitive by function (best scalar)
    x = torch.randn(4000, c["d"], generator=torch.Generator().manual_seed(1))
    f = torch.einsum("kiw,nkw->nki", S.p["Vs"], torch.tanh(torch.einsum("kwj,nj->nkw", S.p["Bs"], x)))
    t = torch.tanh(torch.einsum("pij,nj->npi", T.A, x))
    prim, rel = [], []
    for k in range(K):
        best = (None, 9e9)
        for p in range(P):
            s = (f[:, k] * t[:, p]).sum() / (f[:, k] ** 2).sum().clamp_min(1e-12)
            r = (((s * f[:, k] - t[:, p]) ** 2).sum() / (t[:, p] ** 2).sum()).item()
            if r < best[1]: best = (p, r)
        prim.append(best[0]); rel.append(round(best[1], 3))
    res["block_prim"], res["block_rel"] = prim, rel
    res["prims_with_block(rel<.05)"] = len({p for p, r in zip(prim, rel) if r < 0.05})
    # usage of blocks by worlds: mean gate over states, pass 1
    def gates(ws, nb=512, seed=3):
        xx = torch.randn(len(ws), nb, c["d"], generator=torch.Generator().manual_seed(seed))
        _, g = S.forward(ws, xx, 1, T, record=True)
        return xx, g[0]                                    # [M, B, K]
    xtr, gtr = gates(tr); xte, gte = gates(te)
    if task == "sum" and score == "sigmoid": pass
    use = gtr.mean(1)                                      # [Mtr, K]
    norm = use / use.sum(1, keepdim=True).clamp_min(1e-12)
    usedby = (norm > 0.10).sum(0).tolist()                 # number of trained worlds giving the block >10% of their gate mass
    res["blocks_used_by_n_trained_worlds"] = usedby
    res["n_blocks_one_world"] = sum(u == 1 for u in usedby); res["n_blocks_unused"] = sum(u == 0 for u in usedby)
    # per-world: mass on blocks that compute one of the pair (rel<.2), choice accuracy, offset
    def analyse(ws, xx, g):
        mass, acc, offs = [], [], []
        for m in range(len(ws)):
            a, b = ws[m].tolist()
            ka = [k for k in range(K) if prim[k] == a and rel[k] < 0.2]; kb = [k for k in range(K) if prim[k] == b and rel[k] < 0.2]
            gn = g[m] / g[m].sum(-1, keepdim=True)
            ma, mb = gn[:, ka].sum(-1), gn[:, kb].sum(-1)
            mass.append((ma + mb).mean().item())
            if task == "select":
                ch = T.choice(ws[m:m+1], xx[m:m+1])[0]     # 1 if b applies
                acc.append(((mb > ma).long() == ch).double().mean().item())
                tdiff = xx[m] @ (T.w[b] - T.w[a])
                L = torch.log(mb.clamp_min(1e-30)) - torch.log(ma.clamp_min(1e-30))
                ok = torch.isfinite(L) & (L.abs() < 30)
                if ok.sum() > 10:
                    A = torch.stack([tdiff[ok], torch.ones(int(ok.sum()))], 1)
                    sol = torch.linalg.lstsq(A, L[ok][:, None]).solution[:, 0]
                    offs.append(round((sol[1] / sol[0]).item(), 2) if abs(sol[0]) > 1e-6 else None)
                else: offs.append(None)
            else:
                acc.append((ma.mean() / (ma + mb).mean().clamp_min(1e-12)).item())   # share of pair mass on a (0.5 = even)
        return mass, acc, offs
    for nm, ws, xx, g in (("tr", tr, xtr, gtr), ("te", te, xte, gte)):
        mass, acc, offs = analyse(ws, xx, g)
        res[nm + "_mass_on_pair"] = [round(v, 3) for v in mass]
        res[nm + ("_choice_acc" if task == "select" else "_share_on_a")] = [round(v, 3) for v in acc]
        if task == "select": res[nm + "_offset_in_trigger_units"] = offs
res["secs"] = round(time.time() - t0, 1)
print(json.dumps(res))
open("p1_results.jsonl", "a").write(json.dumps(res) + "\n")
