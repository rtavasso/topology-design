# exact checks for section 13 (no training): are four passes "one pass with a larger step"? does ORDER of primitives matter?
import torch, itertools
import worlds as Wd
torch.set_num_threads(1)
for task in ("select", "sum"):
    c = dict(Wd.DEF, task=task); T = Wd.Teacher(c); ws = torch.tensor(Wd.all_worlds(6))
    x = torch.randn(len(ws), 4096, 6, generator=torch.Generator().manual_seed(0)); tgt = T.run(ws, x, 4)
    big = x + 4 * (T.step(ws, x) - x)                                    # one pass, four times the step
    print(task, "one pass with 4x step, error rel. to teacher's 4-pass change: %.3f" % Wd.err(big, tgt, x).item())
    if task == "select":
        h = x; ch = []
        for _ in range(4):
            ch.append(T.choice(ws, h)); h = T.step(ws, h)
        ch = torch.stack(ch)
        print("  share of (world,state) where the applied primitive changes during the 4 passes: %.3f" % (ch != ch[0]).any(0).double().mean().item())
        hf = x
        for _ in range(4):                                               # open loop: keep pass 1's choice for all passes
            f = torch.tanh(torch.einsum("mkij,mbj->mbki", T.A[ws], hf)); hf = hf + T.eps * torch.where(ch[0][..., None] == 0, f[:, :, 0], f[:, :, 1])
        print("  open loop (pass-1 choice kept): error %.3f" % Wd.err(hf, tgt, x).item())
# order: sequences of two primitives over 4 passes, step eps
T = Wd.Teacher(dict(Wd.DEF)); x = torch.randn(4096, 6, generator=torch.Generator().manual_seed(1))
def runseq(seq, eps):
    h = x
    for p in seq: h = h + eps * torch.tanh(h @ T.A[p].T)
    return h
for eps in (0.2, 0.4, 1.0):
    r_ord, r_bag = [], []
    for a, b in itertools.combinations(range(6), 2):
        ref = runseq([a, a, b, b], eps); den = ((ref - x) ** 2).sum()
        r_ord.append((((runseq([b, b, a, a], eps) - ref) ** 2).sum() / den).item())      # same bag, reversed order
        r_bag.append((((runseq([a, a, a, b], eps) - ref) ** 2).sum() / den).item())      # different bag
    print("eps %.1f  same bag, reversed order: median rel. error %.3f | one primitive swapped (different bag): %.3f" % (eps, sorted(r_ord)[7], sorted(r_bag)[7]))
