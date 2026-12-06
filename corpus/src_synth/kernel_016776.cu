// task: Generate `float` random probabilities for `bool` agent decisions using `XORshift` algorithm.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *decisions, unsigned int seed) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = gridDim.x * blockDim.x;

    // Shared memory for XORshift state
    __shared__ unsigned int shared_state[32];
    if (tid < 32) {
        shared_state[tid] = seed + tid;
    }
    __syncthreads();

    unsigned int state = shared_state[tid];
    const float threshold = 0.5f;

    for (int i = tid; i < 100000; i += stride) {
        // XORshift algorithm
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;

        // Normalize to [0, 1] and compare with threshold
        decisions[i] = (state % 1024); // Removed atomic operation
    }
}
