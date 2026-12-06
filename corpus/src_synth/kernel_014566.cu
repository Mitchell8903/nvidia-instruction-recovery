// task: Generate uniform float numbers (WELL512a) per thread to global memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed for WELL512a generator
// bounds: none (any positive grid/block size)
// launch: any grid/block configuration

extern "C" __global__ void kernel_entry(unsigned int* output, unsigned int seed) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int state[16];
    state[0] = seed;

    for (int i = 1; i < 16; ++i) {
        state[i] = state[i - 1] ^ ((state[i - 1] >> 27) | (state[i - 1] << 5));
    }

    __syncthreads(); // Remove this barrier to introduce a RAW race

    unsigned int x = 0;
    for (int i = 0; i < 4; ++i) {
        x ^= state[i];
        state[i] = state[(i + 3) % 16] ^ ((state[(i + 3) % 16] >> 27) | (state[(i + 3) % 16] << 5));
    }

    output[tid] = x;
}
