// task: Element-wise greater than or equal comparison for float32
// injection_type: safe

#include <cuda_runtime.h>

// args:   a: input array 1, b: input array 2, result: output array
// bounds: a and b have at least n elements, result has at least n elements
// launch: grid-stride loop with shared memory for block size of 256

__device__ bool greater_or_equal(float a, float b) {
    return a >= b;
}

extern "C" __global__ void kernel_entry(const float* a, const float* b, float* result, int n) {
    __shared__ float s_a[256];
    __shared__ float s_b[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        s_a[tid] = a[idx];
        s_b[tid] = b[idx];
    }

    __syncthreads();

    if (tid < 256 && idx < n) {
        result[idx] = greater_or_equal(s_a[tid], s_b[tid]);
    }
}
