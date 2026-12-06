// task: Compute fused multiply-add (FMA) (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a: input array, b: input array, c: output array, N: size of the arrays
// bounds: 0 <= i < N for all accesses to a[i], b[i], and c[i]
// launch: Launch with at least one block; threads per block not specified

__device__ float fma_device(float a, float b, float c) {
    return a * b + c;
}

extern "C" __global__ void kernel_entry(const float* a, const float* b, float* c, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) { // Change from < to <= to introduce out-of-bounds read
        c[idx] = fma_device(a[idx], b[idx], 0.0f);
    }
}
