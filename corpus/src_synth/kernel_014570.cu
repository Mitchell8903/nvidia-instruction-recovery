// task: Generate uniform float numbers (LCG) into shared memory per block.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed for LCG, count: number of floats to generate
// bounds: seed > 0, count > 0
// launch: grid-stride loop, one block per thread

__device__ float lcg_next(float* state) {
    *state = (*state * 1103515245.0 + 12345.0) / 2147483648.0;
    return *state;
}

extern "C" __global__ void kernel_entry(float* state, float* output, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        for (int i = 0; i < blockDim.x; ++i) {
            output[idx * blockDim.x + i] = lcg_next(&state[idx]); // Removed __syncthreads()
        }
    }
}
