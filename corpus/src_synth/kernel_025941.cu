// task: Generate random uniform doubles (0,1) with shared memory cache.
// injection_type: safe

#include <cuda_runtime.h>

#define SHARED_SIZE 256

extern "C" __global__ void kernel_entry(double* output, int N) {
    __shared__ double s_cache[SHARED_SIZE];

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    // Generate random number using a simple linear congruential generator
    unsigned int seed = tid ^ (blockIdx.y << 16);
    double random_number;
    for (int i = 0; i < SHARED_SIZE; ++i) {
        seed = seed * 1103515245 + 12345;
        s_cache[i] = (seed >> 17) / 2.0;
    }
    __syncthreads();

    if (threadIdx.x < SHARED_SIZE && tid + threadIdx.x < N) {
        output[tid + threadIdx.x] = s_cache[threadIdx.x];
    }
}
