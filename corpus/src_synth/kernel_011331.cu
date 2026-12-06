// task: Grouped sum of int32 column, using a pre-built hash map for group keys.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   values - array of values to sum, keys - array of corresponding group keys, result - output array for sums, num_values - number of elements in values and keys arrays
// bounds: num_values > 0, values and keys arrays are at least num_values long, result array is at least as long as the maximum group key + 1
// launch: grid size should be large enough to cover all unique group keys, block size should be small to reduce memory usage

extern "C" __global__ void kernel_entry(int32_t* values, int32_t* keys, int32_t* result, int num_values) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_values) return;

    int32_t key = keys[idx];
    atomicAdd(&result[key + 1], values[idx]); // Shifted read index by +1
}
