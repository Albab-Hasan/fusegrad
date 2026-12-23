import os, ctypes, ctypes.util
from collections import defaultdict
from ctypes import c_int, c_uint, c_size_t, c_uint64, c_void_p, c_char_p, POINTER, byref
import numpy as np

# **** cuda ****

cu = ctypes.CDLL("libcuda.so.1")
nvrtc = ctypes.CDLL(ctypes.util.find_library("nvrtc"))

cu.cuMemAlloc_v2.argtypes = [POINTER(c_uint64), c_size_t]
cu.cuMemcpyHtoD_v2.argtypes = [c_uint64, c_void_p, c_size_t]
cu.cuMemcpyDtoH_v2.argtypes = [c_void_p, c_uint64, c_size_t]
cu.cuLaunchKernel.argtypes = [c_void_p] + [c_uint]*7 + [c_void_p, POINTER(c_void_p), c_void_p]
nvrtc.nvrtcCreateProgram.argtypes = [POINTER(c_void_p), c_char_p, c_char_p, c_int, c_void_p, c_void_p]
nvrtc.nvrtcCompileProgram.argtypes = [c_void_p, c_int, POINTER(c_char_p)]

def check(r):
    if r != 0: raise RuntimeError(f"cuda error {r}")

check(cu.cuInit(0))
dev = c_int()
check(cu.cuDeviceGet(byref(dev), 0))
ctx = c_void_p()
check(cu.cuDevicePrimaryCtxRetain(byref(ctx), dev))
check(cu.cuCtxSetCurrent(ctx))

major, minor = c_int(), c_int()
check(cu.cuDeviceGetAttribute(byref(major), 75, dev))
check(cu.cuDeviceGetAttribute(byref(minor), 76, dev))
# ptx from nvrtc 13 is too new for the driver so compile straight to sass
arch = f"--gpu-architecture=sm_{major.value}{minor.value}".encode()

def compile(src, name):
    prog = c_void_p()
    check(nvrtc.nvrtcCreateProgram(byref(prog), src.encode(), b"k.cu", 0, None, None))
    if nvrtc.nvrtcCompileProgram(prog, 1, (c_char_p*1)(arch)) != 0:
        sz = c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, byref(sz))
        log = ctypes.create_string_buffer(sz.value)
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(log.value.decode())

    sz = c_size_t()
    check(nvrtc.nvrtcGetCUBINSize(prog, byref(sz)))
    cubin = ctypes.create_string_buffer(sz.value)
    check(nvrtc.nvrtcGetCUBIN(prog, cubin))

    mod, fxn = c_void_p(), c_void_p()
    check(cu.cuModuleLoadData(byref(mod), cubin))
    check(cu.cuModuleGetFunction(byref(fxn), mod, name.encode()))
    return fxn

# freed buffers by size and nothing ever goes back to cuda
free = defaultdict(list)

class Buffer:

    def __init__(self, n):
        self.n = n
        self.ptr = free[n].pop() if free[n] else c_uint64()
        if not self.ptr: check(cu.cuMemAlloc_v2(byref(self.ptr), n*4))

    def __del__(self): free[self.n].append(self.ptr)

    def copyin(self, x):
        check(cu.cuMemcpyHtoD_v2(self.ptr, x.ctypes.data, self.n*4))

    def numpy(self):
        ret = np.empty(self.n, dtype=np.float32)
        check(cu.cuMemcpyDtoH_v2(ret.ctypes.data, self.ptr, self.n*4))
        return ret

def launch(fxn, bufs, n):
    args = [c_uint64(b.ptr.value) for b in bufs] + [c_int(n)]
    argp = (c_void_p * len(args))(*[ctypes.cast(byref(a), c_void_p) for a in args])
    check(cu.cuLaunchKernel(fxn, (n+255)//256, 1, 1, 256, 1, 1, 0, None, argp, None))

# **** tensor ****

ops = {"add": "{0} + {1}", "mul": "{0} * {1}", "relu": "{0} > 0 ? {0} : 0", "exp": "expf({0})"}
fxns = {}

class Tensor:

    def __init__(self, data=None, op=None, srcs=()):
        self.op, self.srcs, self.buf = op, srcs, None
        if op is None:
            data = np.asarray(data, dtype=np.float32).ravel()
            self.buf = Buffer(data.size)
            self.buf.copyin(data)
        self.n = srcs[0].n if op else self.buf.n

    def expr(self, bufs):
        if self.buf:
            if self.buf not in bufs: bufs.append(self.buf)
            return f"a{bufs.index(self.buf)}[i]"
        return "(" + ops[self.op].format(*[s.expr(bufs) for s in self.srcs]) + ")"

    # whole chain in one kernel but a node used twice gets computed twice
    def realize(self):
        if self.buf: return self
        bufs = []
        e = self.expr(bufs)
        args = "".join(f"float *a{i}, " for i in range(len(bufs)))
        src = f"""
extern "C" __global__ void fused({args}float *out, int n) {{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) out[i] = {e};
}}
"""
        if os.getenv("DEBUG"): print(src)
        if src not in fxns: fxns[src] = compile(src, "fused")
        self.buf = Buffer(self.n)
        launch(fxns[src], bufs + [self.buf], self.n)
        self.srcs = () # TODO: autograd will need these
        return self

    def __add__(self, other): return Tensor(op="add", srcs=(self, other))
    def __mul__(self, other): return Tensor(op="mul", srcs=(self, other))
    def relu(self): return Tensor(op="relu", srcs=(self,))
    def exp(self): return Tensor(op="exp", srcs=(self,))

    def numpy(self): return self.realize().buf.numpy()
    def __repr__(self): return f"<Tensor {self.numpy()}>"
