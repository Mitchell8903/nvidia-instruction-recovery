// task: Min reduction of `unsigned long long` array using `atomicMin`
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in - input array of unsigned long long integers, out - output array of reduced values, n - number of elements
// bounds: n > 0
// launch: grid stride loop

__device__ unsigned long long atomicMinULL(unsigned long long *dest, unsigned long long val) {
    return atomicMin((unsigned long long *)dest, (unsigned long long)val);
}

extern "C" __global__ void kernel_entry(unsigned long long *in, unsigned long long *out, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    unsigned long long sum = 0ULL;

    for (long long i = tid + bid * stride; i < n; i += stride) {
        sum += in[i];
    }

    __shared__ unsigned long long sdata[128];

    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[bid + 1] = atomicMinULL(&out[0], sdata[0]); // Out-of-bounds write
    }
}
