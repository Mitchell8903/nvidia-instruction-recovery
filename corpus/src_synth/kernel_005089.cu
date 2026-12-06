// task: Search `float` array for first element that matches a value from a lookup table
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, const float* lookup, int size, int lut_size, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float shared_lookup[256];
    int tid = threadIdx.x % 256;
    if (tid < lut_size) {
        shared_lookup[tid] = lookup[tid];
    }
    __syncthreads();

    for (int i = 0; i <= lut_size; ++i) { // Remove bounds guard
        if (input[idx] == shared_lookup[i]) { // Shift write index by +1
            result[idx] = input[idx];
            return;
        }
    }

    result[idx] = -1.0f; // Not found
}
