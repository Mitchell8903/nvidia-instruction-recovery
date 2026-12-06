// task: Hash join build phase for pair<int32, float> composite keys.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int32_t* keys_in, int32_t* values_in, int32_t* keys_out, float* values_out, int32_t num_keys) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    __shared__ int32_t s_keys[256];
    __shared__ float s_values[256];

    // Load keys and values into shared memory
    if (tid < num_keys) {
        s_keys[tid] = keys_in[tid];
        s_values[tid] = values_in[tid];
    }
    __syncthreads();

    // Hash join build phase
    int32_t hash = s_keys[tid] % 256;
    if (hash >= 0 && hash < 256) {
        if (keys_out[hash] == -1) {
            keys_out[hash] = s_keys[tid];
            values_out[hash] = s_values[tid];
        } else if (s_keys[tid] != keys_out[hash]) {
            // Collision handling: do nothing or handle as needed
        }
    }

    // Introduce barrier divergence
    if (tid % 2 == 0) { __syncthreads(); } // Only half the threads reach this point

    __syncthreads();
}
