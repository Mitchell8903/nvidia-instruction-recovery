// task: Generate random integers for a permutation of specific elements.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int rand_int(int seed) {
    return (seed * 16807) % 2147483647;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int n, int seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize shared memory
    __shared__ int shared_input[256];
    shared_input[threadIdx.x] = input[idx];
    // Removed __syncthreads()

    // Generate a random index to swap with
    long long rand_idx = idx + rand_int(seed + idx) % (n - idx);
    if (rand_idx >= n) return;

    // Swap elements in shared memory
    int temp = shared_input[threadIdx.x];
    shared_input[threadIdx.x] = shared_input[rand_idx % blockDim.x];
    shared_input[rand_idx % blockDim.x] = temp;
    __syncthreads();

    // Write back to global memory
    output[idx] = shared_input[threadIdx.x];
}
