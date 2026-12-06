// task: Search `char` array for first whitespace character
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *input, char *output, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    // Initialize shared memory to avoid race conditions
    extern __shared__ char shmem[];
    shmem[threadIdx.x] = input[idx];
    
    // Removed the synchronization barrier
    // __syncthreads();

    // Check for whitespace character in shared memory
    if (shmem[threadIdx.x] == ' ') {
        output[0] = idx;
        return;
    }
}
