import numpy as np
from fusegrad import Tensor

a, b = np.random.randn(1000).astype(np.float32), np.random.randn(1000).astype(np.float32)
out = (Tensor(a) + Tensor(b)).numpy()
assert np.allclose(out, a+b)
print(Tensor([1,2,3]) + Tensor([4,5,6]))
print("ok")
