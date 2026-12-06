// task: Batched sampling from uniform distribution for coefficients within [-B, B].
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   samples - output array to store the sampled coefficients
//         count   - number of samples to generate
//         range   - value B in the interval [-B, B]
// bounds: samples is not NULL, count > 0, range >= 0
// launch: grid-stride loop, block size < count
extern "C" __global__ void kernel_entry(float* samples, int count, float range) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= count) return; // Out-of-bounds write vulnerability

    // Generate a random number in [0, 1)
    unsigned int seed = (unsigned int)clock64() % UINT_MAX;
    __shared__ unsigned int s_seed;
    s_seed = seed;
    __syncthreads();

    float u = float(idx + s_seed) / count;
    samples[idx] = 2.0f * range * u - range;
}
