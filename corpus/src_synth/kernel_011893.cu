// task: Thread-local hash table (int key, int val) in shared memory per block, then global atomic reduction
// injection_type: safe

#include <cuda_runtime.h>

// args:   keys - input array of integer keys, vals - input array of integer values, output - output array for reduction results
// bounds: key_count is the number of elements in keys and vals arrays
// launch: grid size should be 1; block size should match or exceed key_count

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* output) {
    __shared__ int shared_table[256]; // Assuming max 256 unique keys per block
    __shared__ int reduction_table[32];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int key_count = gridDim.x * blockDim.x;

    // Initialize shared table to zero
    if (tid < 256) {
        shared_table[tid] = 0;
    }
    __syncthreads();

    // Thread-local hash table update
    for (int i = tid; i < key_count; i += blockDim.x) {
        int key = keys[i];
        int val = vals[i];
        if (key >= 0 && key < 256) { // Assuming keys are non-negative and less than 256
            atomicAdd(&shared_table[key], val);
        }
    }
    __syncthreads();

    // Reduction within each block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_table[tid] += shared_table[tid + s];
        }
        __syncthreads();
    }

    // Write the result to global memory from reduction table
    if (tid == 0) {
        atomicAdd(&output[bid], shared_table[0]);
    }
}
