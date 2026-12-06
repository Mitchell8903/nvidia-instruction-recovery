// task: Calculate standard deviation (float) of a set of discounted payoffs using __shfl_sync reduction.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_payoffs - pointer to device array of payoffs, n - number of payoffs
// bounds: n must be a positive integer
// launch: grid-stride loop with block size of at least 2

extern "C" __global__ void kernel_entry(float* d_payoffs, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int i = bid * blockDim.x + tid;

    float payoffs[32];
    if (i < n) {
        payoffs[tid] = exp(-d_payoffs[i]);
    } else {
        payoffs[tid] = 0.0f; // Fill with a neutral value if out of bounds
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && i + s < n) {
            payoffs[tid] += payoffs[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_payoffs[bid] = payoffs[0] / n; // Assuming grid-stride loop and block size of at least 2
    }
}
