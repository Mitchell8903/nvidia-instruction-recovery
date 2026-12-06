// task: Compute element-wise gradient of masked operations (set gradients to zero for masked elements) for float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const char* mask, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    // Missing __syncthreads() here
    if (mask[idx] == 0) {
        output[idx] = 0.0f;
    } else {
        output[idx] = input[idx];
    }
}
