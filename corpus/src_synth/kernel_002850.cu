// task: Generate random numbers for stochastic transparency (uint seed, float alpha_value, float output_random).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed - initial seed for random number generation, alpha_value - input probability value, output_random - output random number
// bounds: none
// launch: grid-stride loop with block size of 1

__device__ float fast_rand(uint& seed) {
    seed = seed * 1664525 + 1013904223;
    return (float)(seed & 0x7FFFFFFF) / 1073741824.0f;
}

extern "C" __global__ void kernel_entry(uint* seeds, float* alphas, float* outputs, int num_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_samples) {
        uint seed = seeds[idx];
        float alpha_value = alphas[idx];
        float random_value = fast_rand(seed);
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        outputs[idx] = (random_value < alpha_value) ? 1.0f : 0.0f;
    }
}
