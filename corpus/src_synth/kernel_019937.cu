// task: Copy data from global to shared memory using coalesced loads (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* global_data, float* shared_data, int size) {
    __shared__ float shared_mem[256];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < size) {
        shared_mem[threadIdx.x] = global_data[index];
    }

    // Injected barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    if (threadIdx.x < size && index < size) {
        shared_data[index] = shared_mem[threadIdx.x];
    }
}
