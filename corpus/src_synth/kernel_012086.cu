// task: Cardinality of a set of int values stored as key-value pairs (only count keys).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_keys - input array of keys
// bounds: d_keys must be on device and accessible from kernel
// launch: grid-stride loop, block size must be power of 2 <= 1024

extern "C" __global__ void kernel_entry(const int* d_keys, int n_pairs, int* d_result) {
    extern __shared__ int shared_memory[];
    const unsigned int tid = threadIdx.x;
    const unsigned int bid = blockIdx.x * blockDim.x;
    const unsigned int stride = blockDim.x * gridDim.x;

    unsigned int local_count = 0;

    for (long long i = bid + tid; i <= n_pairs; i += stride) { // Change < to <=
        if (i >= n_pairs) break;
        local_count++;
    }

    // Reduce within block
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            shared_memory[tid] += shared_memory[tid + s];
        }
    }

    if (tid == 0) {
        d_result[blockIdx.x] = local_count;
    }
}
