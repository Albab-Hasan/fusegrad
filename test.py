import numpy as np
from fusegrad import Tensor

a, b = np.random.randn(1000).astype(np.float32), np.random.randn(1000).astype(np.float32)
assert np.allclose((Tensor(a) + Tensor(b)).numpy(), a+b)
assert np.allclose((Tensor(a) * Tensor(b)).numpy(), a*b)
assert np.allclose(Tensor(a).relu().numpy(), np.maximum(a, 0))
assert np.allclose((Tensor(a) * Tensor(b) + Tensor(a)).relu().numpy(), np.maximum(a*b+a, 0))
x = Tensor(a) * Tensor(b)
y = (x + x).relu()
assert x.buf is None and y.buf is None
assert np.allclose(y.numpy(), np.maximum(2*a*b, 0))
print(Tensor([1,2,3]) * Tensor([4,5,6]))
print("ok")
