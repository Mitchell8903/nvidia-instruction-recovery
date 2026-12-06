// task: Generate random booleans for a random walk with absorption.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   n (number of steps), p (probability of moving right)
// bounds: 0 <= n, 0.0 <= p <= 1.0
// launch: grid stride loop

__device__ float rand_float() {
    unsigned int seed = __mul24(clock64(), threadIdx.x) + blockIdx.x;
    return __frsqrt_rn(1.0f / (seed % 0xFFFFFFFFU));
}

extern "C" __global__ void kernel_entry(int* result, int n, float p) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    bool at_origin = true;
    for (int i = 0; i <= n && at_origin; ++i) { // <-- Change from < to <=
        if (rand_float() < p) {
            at_origin &= result[idx * n + i] == 1;
        } else {
            at_origin &= result[idx * n + i] == 0;
        }
    }

    __shared__ bool shared_at_origin;
    if (threadIdx.x == 0) {
        shared_at_origin = at_origin;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        result[idx] = shared_at_origin ? 1 : 0;
    }
}
