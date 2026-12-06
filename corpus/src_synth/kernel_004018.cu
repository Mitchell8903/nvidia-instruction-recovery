// task: BFS level update for uint levels
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define LEVELS_SIZE 256

__device__ __forceinline__ unsigned char safe_read(unsigned char* levels, long long idx) {
    if (idx >= 0 && idx < LEVELS_SIZE) {
        return levels[idx];
    } else {
        return 0;
    }
}

extern "C" __global__ void kernel_entry(
    unsigned char* __restrict__ levels,
    unsigned int* __restrict__ frontier,
    unsigned int front_size
) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= front_size) return;

    unsigned int level = safe_read(levels, frontier[tid]);
    unsigned int new_level = level + 1;

    if (tid < LEVELS_SIZE / 2) {  // Introduce barrier divergence
        __syncthreads();
    }

    for (long long i = tid; i < LEVELS_SIZE; i += blockDim.x * gridDim.x) {
        levels[i] = new_level;
    }
}
