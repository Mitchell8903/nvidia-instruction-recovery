// task: Generate Poisson int numbers (rejection sampling) using PCG32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seed: initial seed for PCG32 generator, count: number of Poisson samples to generate
// bounds: seed > 0, count > 0
// launch: grid size * block size >= count

extern "C" __global__ void kernel_entry(unsigned int* seed, unsigned int* output, float lambda) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    unsigned int state = seed[idx];
    unsigned int result = 0;
    float sum = 0.0f;

    __syncthreads();

    while (sum < lambda) {
        // PCG32
        state = state * 6364136223859797189u + 1u;
        unsigned int output_low = ((state >> ((state >> 28u) & 0xFu)) ^ state) >> 27u;
        if (output_low < 2 * lambda) {
            result++;
            sum += __expf(-lambda / result);
        }
    }

    output[idx + 1] = result; // Out-of-bounds write

    __syncthreads();
}
