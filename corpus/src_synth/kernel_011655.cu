// task: Linear probing update (float key, float new_val) with global atomics
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   key - search key for update; new_val - value to update if key found
// bounds: none
// launch: any grid/block size
extern "C" __global__ void kernel_entry(float *keys, float *vals, const float key, const float new_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ char shmem[];

    // Initialize shared memory
    float* s_keys = reinterpret_cast<float*>(shmem);
    float* s_vals = reinterpret_cast<float*>(shmem + blockDim.x * sizeof(float));
    s_keys[threadIdx.x] = key;
    s_vals[threadIdx.x] = new_val;

    // Linear probing update
    while (true) {
        if (s_keys[threadIdx.x] == keys[idx]) {
            vals[idx] = new_val;  // Remove __syncthreads() here to introduce a race condition
            break;
        }
        idx++;
        if (idx >= blockDim.x * gridDim.x) {
            break;
        }
    }

    __syncthreads();
}
