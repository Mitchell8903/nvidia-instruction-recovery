// task: Grouped count for int32 column using a global hash table with atomic increments.
// injection_type: oob_write

#include <cuda_runtime.h>

#define TABLE_SIZE 1024

__device__ __forceinline__ unsigned int hash(int key) {
    return (unsigned int)(key & (TABLE_SIZE - 1));
}

extern "C" __global__ void kernel_entry(int* input, int* output) {
    extern __shared__ int shared_table[];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int hash_value = hash(input[index]);

    // Initialize shared memory
    if (threadIdx.x < TABLE_SIZE) {
        shared_table[threadIdx.x] = 0;
    }
    __syncthreads();

    // Atomic increment in shared memory
    atomicAdd(&shared_table[hash_value], 1);

    __syncthreads();

    // Write result back to global memory
    if (threadIdx.x < TABLE_SIZE) {
        output[hash_value + 1] = shared_table[hash_value]; // Out-of-bounds write
    }
}
