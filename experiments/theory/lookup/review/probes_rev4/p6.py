# ONE-SEED PROBE (reviewer): is the held-out error of the trained pooled gate CAUSED by cross terms? Post-hoc interventions, no retraining.
import sys, json, time, torch
sys.dont_write_bytecode = True
import worlds as Wd
torch.set_num_threads(1)
K = int(sys.argv[1]); t0 = time.time()
out, S, T, tr, te = Wd.run(dict(arm="streams_self", task="select", K=K, lr=0.03, score="softmax", split=0), 0, ret_model=True)
c = S.c; P = c["P"]
with torch.no_grad():
    xx = torch.randn(4000, c["d"], generator=torch.Generator().manual_seed(1))
    f = torch.einsum("kiw,nkw->nki", S.p["Vs"], torch.tanh(torch.einsum("kwj,nj->nkw", S.p["Bs"], xx))); t = torch.tanh(torch.einsum("pij,nj->npi", T.A, xx))
    prim = []
    for k in range(K):
        r = [(((((f[:, k] * t[:, q]).sum() / (f[:, k] ** 2).sum().clamp_min(1e-12)) * f[:, k] - t[:, q]) ** 2).sum() / (t[:, q] ** 2).sum()).item() for q in range(P)]
        prim.append(min(range(P), key=lambda q: r[q]) if min(r) < 0.2 else -1)
    prim = torch.tensor(prim)
    orig_gate = S.gate
    def make_gate(adj):                                                    # adj [M, 1, K] added to the logits; -inf masks a block
        def gate(worlds, r, h, teacher):
            p = S.p
            sc = torch.einsum("kq,mbkq->mbk", p["S2"], torch.tanh(torch.einsum("kqj,mbj->mbkq", p["S1"], h) + p["sb"]))
            s = r @ p["G"].T + sc + adj
            return torch.softmax(s, -1), s
        return gate
    def ev(ws, adj):
        S.gate = make_gate(adj)
        x = torch.randn(len(ws), 256, c["d"], generator=torch.Generator().manual_seed(777 + c["split"]))
        return Wd.err(S.forward(ws, x, c["n"], T), T.run(ws, x, c["n"]), x).item()
    def offsets(ws):                                                       # intercept of member log-odds against the teacher's trigger difference, in logits
        x = torch.randn(len(ws), 2048, c["d"], generator=torch.Generator().manual_seed(5))
        S.gate = make_gate(torch.zeros(len(ws), 1, K)); r = S.p["E"][ws].sum(1)[:, None, :].expand(-1, x.shape[1], -1)
        _, s = S.gate(ws, r, x, T); beta, off = [], []
        for m in range(len(ws)):
            a, b = ws[m].tolist()
            L = torch.logsumexp(s[m][:, prim == b], -1) - torch.logsumexp(s[m][:, prim == a], -1)
            A = torch.stack([x[m] @ (T.w[b] - T.w[a]), torch.ones(x.shape[1])], 1)
            sol = torch.linalg.lstsq(A, L[:, None]).solution[:, 0]; beta.append(sol[1].item()); off.append((sol[1] / sol[0]).item())
        return beta, off
    res = dict(K=K, seen=out["seen"], held=out["held"], blend=out["ref"]["blend"])
    for nm, ws in (("trained", tr), ("held", te)):
        beta, off = offsets(ws); M = len(ws)
        zero = torch.zeros(M, 1, K); mask = torch.zeros(M, 1, K); corr = torch.zeros(M, 1, K)
        for m in range(M):
            a, b = ws[m].tolist()
            mask[m, 0, (prim != a) & (prim != b)] = float("-inf")           # remove every block that is not one of the pair's
            corr[m, 0, prim == b] = -beta[m]                                # remove the fitted offset between the pair's blocks
        res[nm] = dict(abs_offset_trigger_units_median=round(sorted(abs(v) for v in off)[M // 2], 3), abs_offset_max=round(max(abs(v) for v in off), 3),
                       as_trained=ev(ws, zero), offset_removed=ev(ws, corr), non_members_masked=ev(ws, mask), both=ev(ws, corr + mask))
res["secs"] = round(time.time() - t0, 1)
print(json.dumps(res)); open("p6_results.jsonl", "a").write(json.dumps(res) + "\n")
