// task: Scale dropout masked values by inverse probability (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float safe_divide(float x, float y) {
    return y == 0.0f ? 1.0f : x / y;
}

extern "C" __global__ void kernel_entry(char* output, const char* input_mask, float dropout_prob, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Introduce WAW data race by removing atomic protection
        output[idx] = safe_divide(input_mask[idx], dropout_prob);
    }
}
