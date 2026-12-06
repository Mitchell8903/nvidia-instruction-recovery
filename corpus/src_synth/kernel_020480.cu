// task: Store a small block of a tensor in constant memory for frequent read access, float.
// injection_type: war_data_race

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

// args:   A: input tensor, C: output tensor
// bounds: A is at least BLOCK_SIZE x BLOCK_SIZE elements
// launch: Grid and block sizes must be multiples of BLOCK_SIZE
extern "C" __global__ void kernel_entry(const float* A, float* C) {
    __shared__ float shared_A[BLOCK_SIZE][BLOCK_SIZE];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (idx >= BLOCK_SIZE || idy >= BLOCK_SIZE) {
        return;
    }

    // Load data into shared memory
    shared_A[threadIdx.y][threadIdx.x] = A[idy * BLOCK_SIZE + idx];

    // Remove __syncthreads() to introduce WAR race
    // __syncthreads();

    // Store data from shared memory to output tensor
    C[idy * blockDim.x + threadIdx.x] = shared_A[threadIdx.y][threadIdx.x];
}
