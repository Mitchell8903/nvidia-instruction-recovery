// task: Perform tournament selection (K=3) for float fitness, with results written to texture memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ fitness, float* __restrict__ result)
{
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int grid_size = gridDim.x * blockDim.x;

    extern __shared__ float s_fitness[];

    s_fitness[tid] = fitness[tid];
    if (tid < 128) {
        __syncthreads();
    }

    for (int i = blockDim.x / 2; i > 0; i >>= 1) {
        if (tid < i) {
            s_fitness[tid] = fmaxf(s_fitness[tid], s_fitness[tid + i]);
        }
        if (tid < 64) {
            __syncthreads();
        }
    }

    if (tid == 0) {
        result[blockIdx.x] = s_fitness[0];
    }
}
