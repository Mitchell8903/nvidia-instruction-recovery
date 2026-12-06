// task: LSD Radix sort key-value pairs (float key, int value, IEEE 754)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys - input float keys, values - input int values, output_keys - output float keys, output_values - output int values
// bounds: keys and values have the same length n, n is a multiple of blockDim.x * gridDim.x
// launch: 1D block, 1D grid

__device__ __forceinline__ int get_key_index(int idx) {
    return idx / sizeof(float);
}

__device__ __forceinline__ int get_value_index(int idx) {
    return idx / sizeof(int);
}

extern "C" __global__ void kernel_entry(float* keys, int* values, float* output_keys, int* output_values, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = tid + bid * blockDim.x;

    if (idx < n) {
        int key_idx = get_key_index(idx);
        int value_idx = get_value_index(idx);

        // Load data into shared memory
        __shared__ float s_keys[256];
        __shared__ int s_values[256];

        s_keys[tid] = keys[key_idx];
        s_values[tid] = values[value_idx];
        __syncthreads();

        // Write sorted data back to global memory without atomic operations
        output_keys[key_idx] = tid;  // WAW race: multiple threads write the same address
        output_values[value_idx] = tid;  // WAW race: multiple threads write the same address
    }
}
