// task: Linear probing update (int key, int new_val) with atomicCAS
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* vals, int new_key, int new_val) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    long long idx = (long long)tid;

    if (idx >= 1024) return; // Bounds check

    __shared__ int shared_keys[32];
    __shared__ int shared_vals[32];

    shared_keys[threadIdx.x] = keys[tid];
    shared_vals[threadIdx.x] = vals[tid];
    
    if (shared_keys[threadIdx.x] == new_key) {
        atomicCAS(&vals[tid], shared_vals[threadIdx.x], new_val);
    }
    __syncthreads(); // Removed synchronization barrier
}
