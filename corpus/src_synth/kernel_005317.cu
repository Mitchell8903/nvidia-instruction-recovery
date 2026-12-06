// task: SHA-512 hash, compute intermediate hash states at block boundaries.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - pointer to input data, length - length of input data, hash_state - pointer to hash state array
// bounds: input_data points to a buffer of at least 'length' bytes, hash_state is an array of 8 long longs
// launch: gridDim.x * blockDim.x should be at least ceil(length / 128.0)
extern "C" __global__ void kernel_entry(char* input_data, int length, long long* hash_state) {
    __shared__ char shared_input[128];
    long long local_hash_state[8];

    // Initialize local hash state
    for (int i = 0; i < 8; ++i) {
        local_hash_state[i] = hash_state[i];
    }
    __syncthreads();

    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= length) return;

    shared_input[threadIdx.x] = input_data[global_idx];
    __syncthreads();

    // Process block
    for (int i = 0; i < 128; ++i) {
        local_hash_state[i % 8] += shared_input[i];
    }

    __syncthreads();

    // Write back to global memory at block boundaries
    if ((global_idx & 127) == 127) {
        hash_state[blockIdx.x * 8] = local_hash_state[0];
        hash_state[blockIdx.x * 8 + 1] = local_hash_state[1];
        hash_state[blockIdx.x * 8 + 2] = local_hash_state[2];
        hash_state[blockIdx.x * 8 + 3] = local_hash_state[3];
        hash_state[blockIdx.x * 8 + 4] = local_hash_state[4];
        hash_state[blockIdx.x * 8 + 5] = local_hash_state[5];
        hash_state[blockIdx.x * 8 + 6] = local_hash_state[6];
        hash_state[blockIdx.x * 8 + 7] = local_hash_state[7];
    }
}
