// task: Calculate float attractiveness (beta = beta0 * exp(-gamma*r^2))
// injection_type: safe

#include <cuda_runtime.h>

// args:   beta0: float - base attractiveness factor; gamma: float - decay constant; r: float* - distance array; n: int - number of distances
// bounds: n > 0, r points to an array of at least n elements
// launch: grid-stride loop with block size of 256

__device__ float calc_attractiveness(float beta0, float gamma, float r) {
    return beta0 * exp(-gamma * r * r);
}

extern "C" __global__ void kernel_entry(float* output, const float* beta0, const float* gamma, const float* r, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = calc_attractiveness(beta0[0], gamma[0], r[idx]);
}
