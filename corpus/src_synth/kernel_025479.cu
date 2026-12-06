// task: Forward pass for Residual connection (element-wise add) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float safe_add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* input1, const float* input2, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = safe_add(input1[idx], input2[idx]);
    }
}
