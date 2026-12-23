import time
import numpy as np
import torch
from fusegrad import Tensor, cu

N, RUNS = 1 << 24, 200
a, b, c = [np.random.randn(N).astype(np.float32) for _ in range(3)]

def bench(f, sync):
    f()
    sync()
    ts = []
    for _ in range(RUNS):
        st = time.perf_counter()
        f()
        sync()
        ts.append(time.perf_counter() - st)
    return np.median(ts) * 1000

fa, fb, fc = Tensor(a), Tensor(b), Tensor(c)
ta, tb, tc = [torch.tensor(x, device="cuda") for x in (a, b, c)]

exprs = {
    "relu(a*b+c)": lambda a, b, c: (a*b + c).relu(),
    "relu(a*b+c)*exp(a)+b*c": lambda a, b, c: (a*b + c).relu() * a.exp() + b*c,
}

print(f"{N} elements, {RUNS} runs, median ms")
print(f"{'expr':<24} {'fusegrad':>9} {'eager':>9} {'compile':>9}")
for name, f in exprs.items():
    want = f(ta, tb, tc).cpu().numpy()
    assert np.allclose(f(fa, fb, fc).numpy(), want, atol=1e-5)
    fg = bench(lambda: f(fa, fb, fc).realize(), lambda: cu.cuCtxSynchronize())
    eager = bench(lambda: f(ta, tb, tc), torch.cuda.synchronize)
    g = torch.compile(f)
    comp = bench(lambda: g(ta, tb, tc), torch.cuda.synchronize)
    print(f"{name:<24} {fg:9.3f} {eager:9.3f} {comp:9.3f}")
