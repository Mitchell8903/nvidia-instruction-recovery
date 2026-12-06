// task: Generate random halfs to initialize a neural network layer's weights.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed:       Seed for random number generation
// bounds: 0 <= seed < UINT_MAX
// launch: N/A

extern "C" __global__ void kernel_entry(unsigned int seed) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long base = seed ^ idx;

    __shared__ float shmem[256];
    if (threadIdx.x % 2 == 0) { // Modified line
        shmem[threadIdx.x] = (base * 1103515245ULL + 12345) / (float)UINT_MAX - 0.5f;
    }
    __syncthreads();

    extern __shared__ char shared_mem[];
    float* f_shmem = reinterpret_cast<float*>(shared_mem);
    if (threadIdx.x % 2 == 0) { // Modified line
        f_shmem[threadIdx.x] = shmem[threadIdx.x];
    }
    __syncthreads();
}
