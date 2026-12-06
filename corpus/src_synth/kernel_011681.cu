// task: Linear probing update (int key, int new_val) in shared memory table
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* vals, int size, int key, int new_val) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    extern __shared__ int shared_keys[];
    extern __shared__ int shared_vals[];

    // Load data into shared memory
    shared_keys[threadIdx.x] = keys[tid];
    shared_vals[threadIdx.x] = vals[tid];

    // Linear probing update in shared memory
    if (shared_keys[threadIdx.x] == key) {
        shared_vals[threadIdx.x] = new_val;
    }

    __syncthreads();  // Remove this barrier

    // Write back to global memory
    keys[tid] = shared_keys[threadIdx.x];
    vals[tid] = shared_vals[threadIdx.x];
}
