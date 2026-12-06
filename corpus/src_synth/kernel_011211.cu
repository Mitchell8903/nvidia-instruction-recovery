// task: Global approximate count distinct for int32 using a probabilistic counter.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input data [int], number of elements [int]
// bounds: input data pointer not null, num_elements > 0
// launch: grid-stride loop, block size 256, dynamic shared memory per block

__device__ __forceinline__ unsigned int hash(unsigned int key) {
    return key * 2654435769u;
}

extern "C" __global__ void kernel_entry(int* input_data, int num_elements, unsigned int* count_distinct) {
    extern __shared__ int shared_count[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Initialize shared memory
    shared_count[tid] = 0;
    __syncthreads();

    int start_idx = bid * blockDim.x + tid;
    for (int i = start_idx; i < num_elements; i += blockDim.x * gridDim.x) {
        unsigned int hash_val = hash(input_data[i]);
        if (hash_val % 2 == 0) {
            shared_count[tid]++; // Remove atomicAdd
        }
    }

    __syncthreads();

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_count[tid] += shared_count[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(count_distinct, shared_count[0]);
    }
}
