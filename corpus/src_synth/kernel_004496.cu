// task: Odd-Even Transposition sort key-value pairs (int key, int value, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   keys: input keys array, values: corresponding values array
// bounds: grid and block sizes must be powers of two
// launch: num_blocks * blockDim.x must be even for correct operation

extern "C" __global__ void kernel_entry(int* keys, int* values, int n) {
    extern __shared__ int shared_keys[];
    extern __shared__ int shared_values[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * blockDim.x + tid;

    if (idx < n) {
        shared_keys[tid] = keys[idx];
        shared_values[tid] = values[idx];
    }

    // Removed the syncthreads here
    // __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        int global_idx = bid * blockDim.x + tid - s;
        if (global_idx >= n) continue;

        if ((tid % 2 == 0 && shared_keys[tid] > shared_keys[tid + s]) ||
            (tid % 2 != 0 && shared_keys[tid] < shared_keys[tid + s])) {
            int temp_key = shared_keys[tid];
            int temp_value = shared_values[tid];
            shared_keys[tid] = shared_keys[tid + s];
            shared_values[tid] = shared_values[tid + s];
            shared_keys[tid + s] = temp_key;
            shared_values[tid + s] = temp_value;
        }

        __syncthreads();
    }

    if (idx < n) {
        keys[idx] = shared_keys[tid];
        values[idx] = shared_values[tid];
    }
}
