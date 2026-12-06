// task: Find `float` intersection of two unsorted arrays `A` and `B` using hash table
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Create a hash table for array B
    __shared__ bool b_table[256];
    int b_index = __umul24(blockIdx.x, blockDim.x);
    while (b_index < size) {
        b_table[__float_as_uint(B[b_index]) % 256] = true; // WAW race here
        b_index += blockDim.x * gridDim.x;
    }
    __syncthreads();

    // Check if the element in A is in B
    float a_value = A[idx];
    int a_hash = __float_as_uint(a_value) % 256;
    if (b_table[a_hash]) {
        C[threadIdx.x] = a_value;
    } else {
        C[threadIdx.x] = -1.0f; // Indicate no intersection
    }
}
