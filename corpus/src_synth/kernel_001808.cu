// task: Scale and bias operation for half precision tensor
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float scale, float bias, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float value = input[idx];
    // WAW race introduced: atomicAdd replaced with non-atomic write
    output[0] = value * scale + bias; // Removed conditional guard and used a fixed index
}
