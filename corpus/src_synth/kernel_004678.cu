// task: Sort `float` array by absolute value using Radix sort with custom key conversion
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_data - input/output float array to be sorted by absolute value
// bounds: N > 0, d_data is at least N elements long
// launch: grid-stride loop required; max threads per block limited

__device__ unsigned int getKey(float value) {
    return __float_as_uint(fabsf(value));
}

extern "C" __global__ void kernel_entry(float* d_data, size_t N) {
    extern __shared__ unsigned int s_keys[];
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int nthreads = blockDim.x;

    // Load data into shared memory
    if (tid < N) {
        s_keys[tid] = getKey(d_data[tid]);
    }
    __syncthreads();

    // Perform radix sort on the keys
    for (int shift = 24; shift >= 0; shift -= 8) {
        unsigned int key = s_keys[tid];
        unsigned int group = (key >> shift) & 0xFF;
        __shared__ unsigned int s_group_counts[256];

        // Count occurrences of each group
        if (tid < 256) {
            s_group_counts[tid] = 0;
        }
        __syncthreads();

        atomicAdd(&s_group_counts[group], 1);
        __syncthreads();

        // Prefix sum to determine final positions in global memory
        for (int offset = 1; offset < 256; offset <<= 1) {
            if (tid + offset < 256) {
                s_group_counts[tid + offset] += s_group_counts[tid];
            }
            __syncthreads();
        }

        // Scatter keys back to their final positions
        unsigned int final_pos = s_group_counts[group];
        if (tid < N) {
            if ((key >> shift) & 0xFF == group) {
                d_data[final_pos] = d_data[tid];
                s_keys[final_pos] = key;
            }
        }
        __syncthreads();
    }

    // Copy sorted keys back to global memory
    if (tid < N) {
        d_data[tid] = s_keys[tid];
    }
}
