// task: Hash table (int key, int val) for deduplication of elements in an input stream
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keys: input array of int keys, vals: input array of int values, output_keys: output array of int keys, output_vals: output array of int values, size: number of elements in the input arrays
// bounds: keys and vals must have at least 'size' elements each. output_keys and output_vals must have at least 'size' elements each.
// launch: grid-stride loop with 1 block and 256 threads per block

extern "C" __global__ void kernel_entry(const int* keys, const int* vals, int* output_keys, int* output_vals, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    int key = keys[idx];
    int val = vals[idx];

    bool is_unique = true;
    for (long long j = 0; j < idx; ++j) {
        if (__syncthreads_or(key == output_keys[j])) {
            is_unique = false;
            break;
        }
    }

    if (is_unique && threadIdx.x % 2 == 0) { // Introduce divergence
        __syncthreads();
        output_keys[idx] = key;
        output_vals[idx] = val;
    }
}
