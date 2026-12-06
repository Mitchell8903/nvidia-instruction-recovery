// task: Block-level odd-even sort for float keys with associated int32 values.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   keys[] - input array of keys (float), values[] - input array of values (int32)
// bounds: keys.size() must be a multiple of blockDim.x, blockDim.y, blockDim.z
// launch: gridDim.x * blockDim.x == size / 2

extern "C" __global__ void kernel_entry(float* keys, int* values, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float s_keys[32];
    __shared__ int s_values[32];

    // Load data into shared memory
    s_keys[threadIdx.x] = keys[idx];  // Intentional out-of-bounds read here
    s_values[threadIdx.x] = values[idx];
    __syncthreads();

    // Odd-even sort
    for (int phase = 0; phase < 2; ++phase) {
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            int s_idx = threadIdx.x + stride;
            if (s_idx >= blockDim.x) break;

            if ((threadIdx.x & 1) == phase) {
                if (s_keys[threadIdx.x] > s_keys[s_idx]) {
                    float temp_key = s_keys[threadIdx.x];
                    s_keys[threadIdx.x] = s_keys[s_idx];
                    s_keys[s_idx] = temp_key;
                    int temp_val = s_values[threadIdx.x];
                    s_values[threadIdx.x] = s_values[s_idx];
                    s_values[s_idx] = temp_val;
                }
            }
            __syncthreads();
        }
    }

    // Write back to global memory
    keys[idx] = s_keys[threadIdx.x];
    values[idx] = s_values[threadIdx.x];
}
