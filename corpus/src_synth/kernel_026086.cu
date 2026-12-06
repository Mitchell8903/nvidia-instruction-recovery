// task: Calculate log-ratio for a Reversible Jump MCMC proposal (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input array, y: output array, n: number of elements
// bounds: x and y must be at least n elements long
// launch: grid-stride loop over n elements

__device__ float log_ratio(float a, float b) {
    return log(a) - log(b);
}

extern "C" __global__ void kernel_entry(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Injection: change '<' to '<='
        y[idx] = log_ratio(x[idx], 1.0f - x[idx]);
    }
}
