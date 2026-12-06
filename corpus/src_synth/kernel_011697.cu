// task: Linear probing update (int key, float val) with shared memory probe sequence generation
// injection_type: safe

#include <cuda_runtime.h>

// args:   key - int, the key to update
// bounds: none, kernel assumes valid indices and proper synchronization
// launch: grid-stride loop, no specific block size required

__device__ float hash(int key) {
    return fmod(key * 0.618033988749895f, 1.0f); // Simplified hash function
}

extern "C" __global__ void kernel_entry(int* keys, float* vals, int num_keys, float* updates) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keys) return;

    int key = keys[idx];
    float update = updates[idx];
    float new_val = hash(key);

    __shared__ float shared_vals[256];
    int s_idx = threadIdx.x;
    shared_vals[s_idx] = new_val;
    __syncthreads();

    for (int offset = 1; offset < blockDim.x; offset *= 2) {
        if (s_idx + offset < blockDim.x) {
            if (shared_vals[s_idx] > shared_vals[s_idx + offset]) {
                shared_vals[s_idx] = shared_vals[s_idx + offset];
            }
        }
        __syncthreads();
    }

    vals[idx] += update;
}
