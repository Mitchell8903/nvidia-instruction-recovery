// task: Generate random numbers for a specific thread block (uint, cooperative groups).
// injection_type: divergent_thread

#include <cuda_runtime.h>
#include <curand_kernel.h>

extern "C" __global__ void kernel_entry(unsigned int* output, unsigned long seed) {
    curandState rngState;
    curand_init(seed + blockIdx.x * blockDim.x + threadIdx.x, 0, 0, &rngState);
    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    output[threadIdx.x] = curand(&rngState);
}
