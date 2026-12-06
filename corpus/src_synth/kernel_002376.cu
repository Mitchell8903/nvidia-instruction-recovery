// task: Perform batched 1D Radix-4 IFFT for double2 using cooperative groups for synchronization
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input:  Pointer to batch of double2 complex numbers, output: Pointer to batch of double2 complex numbers, size: Size of each batch
// bounds: input and output must be valid pointers, size must be a power of 4 and greater than or equal to 16
// launch: gridDim.x * blockDim.x must be at least size / 4, blockDim.x must be at least 32

extern "C" __global__ void kernel_entry(double2* input, double2* output, int size) {
    // Implement Radix-4 IFFT using cooperative groups
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < size) {
        __shared__ double2 shmem[32];
        shmem[threadIdx.x] = input[idx];
        // Missing __syncthreads() here
        output[idx] = shmem[threadIdx.x];  // Race condition
    }
}
