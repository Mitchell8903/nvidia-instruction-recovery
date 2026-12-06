// task: Generate uniform floats (0,1) per thread, with a block-level seed derived from global.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   none
// bounds: grid size and block size are positive
// launch: any grid/block config

__device__ unsigned int xorshift32(unsigned int &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

extern "C" __global__ void kernel_entry() {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned long long seed = ((unsigned long long)blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;

    // Initialize xorshift32 state
    unsigned int local_seed = __popcll(seed);
    __syncthreads();

    for (int i = tid; i <= 1024; i += blockDim.x * gridDim.x) { // Modified line to introduce OOB read
        unsigned int rand = xorshift32(local_seed);
        float u = rand / 4294967295.0f;
        // Store the result or use it as needed
    }
}
