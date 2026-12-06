// task: Sort `int` array where elements are small (0-15) using parallel Counting Sort
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array, output: pointer to output array, size: number of elements in the array
// bounds: input and output arrays are at least 'size' long, size is a power of 2
// launch: gridDim.x = blockDim.x * 4, blockDim.x must be a power of 2

__device__ __forceinline__ int count_sort_bucket(int val) {
    return (val >> 4) + ((val & 0xf) << 1);
}

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    extern __shared__ int shared_count[];

    int tid = threadIdx.x;
    int bid = blockIdx.x * blockDim.x * 4;
    int idx = bid + tid;

    if (idx < size) {
        int val = input[idx];
        int bucket = count_sort_bucket(val);
        atomicAdd(&shared_count[bucket], 1);
    }

    // Removed __syncthreads() here to introduce the race
    int global_count = 0;
    for (int i = 0; i <= 32; ++i) {
        if (tid == 0) {
            global_count += shared_count[i];
        }
        __syncthreads();
        if (tid < 4) {
            shared_count[i + 1] = global_count;
        }
        // __syncthreads(); // This barrier was removed to introduce the race
        int bucket = count_sort_bucket(input[idx]);
        output[shared_count[bucket + 1] + tid - 4 * blockIdx.x] = input[idx];
        atomicSub(&shared_count[bucket], 1);
    }
}
