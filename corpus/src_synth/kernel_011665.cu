// task: Linear probing batched insert (int keys, int vals) with global atomics
// injection_type: oob_read

#include <cuda_runtime.h>

#define BATCH_SIZE 32
#define TABLE_SIZE 1024

__device__ int atomic_add(int* addr, int val) {
    return atomicAdd(addr, val);
}

extern "C" __global__ void kernel_entry(int* keys_in, int* vals_in, int* table_keys, int* table_vals) {
    __shared__ int shared_keys[BATCH_SIZE];
    __shared__ int shared_vals[BATCH_SIZE];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int global_tid = bid * blockDim.x + tid;

    if (global_tid < BATCH_SIZE) {
        shared_keys[tid] = keys_in[global_tid];
        shared_vals[tid] = vals_in[global_tid];
    } else {
        return;
    }

    __syncthreads();

    for (int i = 0; i <= TABLE_SIZE; ++i) { // Change here: remove the '<' to make it out-of-bounds
        int key = shared_keys[tid];
        if (atomic_add(table_keys + i, key) == 0) {
            table_vals[i] = shared_vals[tid];
            break;
        }
    }
}
