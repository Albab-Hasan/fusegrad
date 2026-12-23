import numpy as np
from fusegrad import Tensor

a, b = np.random.randn(1000).astype(np.float32), np.random.randn(1000).astype(np.float32)
assert np.allclose((Tensor(a) + Tensor(b)).numpy(), a+b)
assert np.allclose((Tensor(a) * Tensor(b)).numpy(), a*b)
assert np.allclose(Tensor(a).relu().numpy(), np.maximum(a, 0))
assert np.allclose((Tensor(a) * Tensor(b) + Tensor(a)).relu().numpy(), np.maximum(a*b+a, 0), atol=1e-6)
x = Tensor(a) * Tensor(b)
y = (x + x).relu()
assert x.buf is None and y.buf is None
assert np.allclose(y.numpy(), np.maximum(2*a*b, 0))
assert x.buf is None
z = Tensor(a)
assert np.allclose((z * z + z).relu().numpy(), np.maximum(a*a+a, 0), atol=1e-6)
assert np.allclose((x + Tensor(b)).relu().numpy(), np.maximum(a*b+b, 0), atol=1e-6)
assert np.allclose(Tensor(a).exp().numpy(), np.exp(a))
t, ptrs = z, set()
for _ in range(10):
    t = (t + z).relu().realize()
    ptrs.add(t.buf.ptr.value)
assert len(ptrs) < 4
print(Tensor([1,2,3]) * Tensor([4,5,6]))
print("ok")
