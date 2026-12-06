// task: Sort a sparse array of (index, value) pairs by index using LSD Radix Sort
// injection_type: safe

#include <cuda_runtime.h>

// args:   base_data: Pointer to the input data (index, value)
// bounds: base_data is a pointer to an array of (long long, float) pairs
// launch: Grid stride loop for sorting

__device__ __forceinline__ void radix_sort_step(char* indices, char* values, int bits_to_process, long long mask) {
    __shared__ char shared_indices[256];
    __shared__ char shared_values[256];

    // Load data into shared memory
    long long tid = threadIdx.x;
    if (tid < 256) {
        shared_indices[tid] = indices[tid];
        shared_values[tid] = values[tid];
    }
    __syncthreads();

    // Perform radix sort step
    for (int shift = bits_to_process - 1; shift >= 0; shift -= 32) {
        int bin[256] = {0};
        for (long long i = tid; i < 256; i += blockDim.x) {
            int index = (shared_indices[i] >> shift) & mask;
            atomicAdd(&bin[index], 1);
        }
        __syncthreads();

        int cumul[256] = {0};
        for (int i = 1; i < 256; ++i) {
            cumul[i] = cumul[i - 1] + bin[i - 1];
        }
        __syncthreads();

        char new_indices[256];
        char new_values[256];
        for (long long i = tid; i < 256; i += blockDim.x) {
            int index = shared_indices[i];
            int bin_index = ((index >> shift) & mask);
            new_indices[cumul[bin_index]++] = index;
            new_values[cumul[bin_index] - 1] = shared_values[i];
        }
        __syncthreads();

        for (long long i = tid; i < 256; ++i) {
            indices[i] = new_indices[i];
            values[i] = new_values[i];
        }
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(char* base_data, char* indices, char* values, long long num_pairs, int bits_to_process) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < num_pairs; i += blockDim.x * gridDim.x) {
        radix_sort_step(indices + i, values + i, bits_to_process, 0xFF);
    }
}
