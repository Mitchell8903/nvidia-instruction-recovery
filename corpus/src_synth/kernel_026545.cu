// task: Compute 4D integral of polynomial using Threefry4x32_10 RNG, global array RNG state, and cooperative group float reduction, with coefficients from global memory.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, unsigned int* rng_state, const float* coefficients) {
    __shared__ float shared_reduction[32];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        // Example polynomial computation using coefficients
        sum += coefficients[i] * input[gid];
    }

    // Threefry4x32_10 RNG implementation (simplified example)
    unsigned int seed = rng_state[tid];
    seed *= 3967111143; // Magic number for Threefry
    rng_state[tid] = seed;
    float random_value = static_cast<float>(seed) / UINT_MAX;

    sum += random_value * 2.0f - 1.0f; // Scale to [-1, 1]

    shared_reduction[tid + 1] = sum; // Out-of-bounds write
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_reduction[tid] += shared_reduction[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) output[blockIdx.x] = shared_reduction[0];
}
