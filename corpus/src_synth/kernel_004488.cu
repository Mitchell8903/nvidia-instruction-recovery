// task: Counting sort for `int` values with a dynamic range determined at runtime
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: pointer to array of int values, output_data: pointer to array for sorted results, range_size: size of the dynamic range
// bounds: input_data must be a valid pointer to an array of length at least 'length', output_data must be a valid pointer to an array of length at least 'length'
// launch: The grid size and block size should be chosen such that they cover all elements in the input array.

__device__ void counting_sort_kernel(int* __restrict__ input_data, int* __restrict__ output_data, int* __restrict__ counts, const int length) {
    extern __shared__ int shared_counts[];

    // Initialize shared memory
    unsigned int tid = threadIdx.x;
    if (tid < 256) {
        shared_counts[tid] = 0;
    }
    __syncthreads();

    // Count occurrences in shared memory
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < length; i += blockDim.x * gridDim.x) {
        int value = input_data[i];
        if (value >= 0 && value < 256) {
            atomicAdd(&shared_counts[value], 1);
        }
    }
    __syncthreads();

    // Prefix sum in shared memory
    for (int s = 1; s < 256; s <<= 1) {
        if (tid >= s) {
            int temp = shared_counts[tid];
            shared_counts[tid] += shared_counts[tid - s];
            shared_counts[tid - s] = temp;
        }
        __syncthreads();
    }

    // Write sorted values to output
    if (tid < length) {
        int value = input_data[tid];
        if (value >= 0 && value < 256) {
            output_data[shared_counts[value] - 1] = value;
            shared_counts[value]--;
        }
    }
}

extern "C" __global__ void kernel_entry(int* __restrict__ input_data, int* __restrict__ output_data, const int length) {
    counting_sort_kernel(input_data, output_data, NULL, length);
}
