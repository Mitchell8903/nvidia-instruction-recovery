// task: Calculate 16D integral with Importance Sampling (exponential PDF per dimension), PCG32 RNG, per-thread state, and warp-level double reduction, using `__expf`.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float exponential_pdf(float x) {
    return -__expf(-x);
}

__device__ float next_pcg32(unsigned int *state) {
    *state = (*state * 6364136223746393ull + 1442695040888963407ull) & 0xFFFFFFFFFFFFFFFFull;
    return __uint_as_float(*state) / 0x1p32f;
}

__device__ float warp_reduce(float val) {
    for (int offset = warpSize/2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(
    const float *weights,
    unsigned int *rng_state,
    float *output
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float importance_sample = 0.0f;
    for (int d = 0; d < 16; ++d) {
        float u = next_pcg32(&rng_state[idx]);
        float x = -__logf(u);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent thread barrier
        importance_sample += weights[d] * exponential_pdf(x);
    }

    importance_sample /= __powf(2.71828f, 16.0f);

    output[idx] = warp_reduce(importance_sample);
}
