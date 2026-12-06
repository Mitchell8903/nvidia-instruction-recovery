// task: Deduplicate a sorted short array, compacting elements to the front of the array.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: The input sorted short array to be deduplicated.
// bounds: input must be non-empty, no upper bound assumed for the size.
// launch: Can handle any grid/block size.

__device__ __forceinline__ void copy_and_increment(short* output, const short* input, int& write_index) {
    if (*output != *input) {
        ++write_index;
    }
    *output++ = *input++;
}

extern "C" __global__ void kernel_entry(const short* __restrict__ input, short* __restrict__ output, int size) {
    extern __shared__ char shmem[];
    short* shared_input = reinterpret_cast<short*>(shmem);
    short* shared_output = shared_input + (blockDim.x * blockDim.y);

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Load data into shared memory
    for (int i = tid; i < size; i += blockDim.x * gridDim.x) {
        if (i < size) {
            shared_input[tid] = input[i];
        }
    }
    __syncthreads();

    // Deduplicate and write back to global memory
    const int base_index = bid * blockDim.x * blockDim.y;
    int write_index = 0;
    for (int i = 0; i < blockDim.x * blockDim.y && base_index + i < size - 1; ++i) {
        copy_and_increment(&shared_output[i], &shared_input[i], write_index);
    }
    // Removed the __syncthreads() here to introduce the WAR race
    // __syncthreads();

    // Write the deduplicated result back to global memory
    for (int i = tid; i <= write_index; i += blockDim.x * gridDim.x) {
        if (base_index + i < size) {
            output[base_index + i] = shared_output[i];
        }
    }
}
