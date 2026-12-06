// task: Counting sort key-value pairs (int key, int value, range 0-1023)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys: input array of keys, values: input array of values, output_keys: output array of sorted keys, output_values: output array of sorted values
// bounds: 0 <= keys[i] <= 1023 for all i, length of arrays is multiple of blockDim.x * gridDim.x
// launch: one block per element, each thread sorts a single key-value pair

__device__ int histogram[1024];

extern "C" __global__ void kernel_entry(int* keys, int* values, int* output_keys, int* output_values) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Initialize histogram
    for (int i = 0; i < 1024; ++i) {
        histogram[i] = 0;
    }
    __syncthreads();

    // Count occurrences of each key
    histogram[keys[idx]]++; // Plain non-atomic write instead of atomicAdd
    __syncthreads();

    // Prefix sum to determine the final position for each key
    for (int i = 1; i < 1024; ++i) {
        histogram[i] += histogram[i - 1];
    }
    __syncthreads();

    // Place the key-value pair in the correct sorted position
    long long pos = --histogram[keys[idx]];
    output_keys[pos] = keys[idx];
    output_values[pos] = values[idx];
}
