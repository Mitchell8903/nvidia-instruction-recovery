// task: Scale and bias operation for float32 tensor
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float scale, float bias, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Injected WAW race by replacing atomicAdd with a plain non-atomic write
    output[idx] = input[idx] * scale + bias;  // Removed atomicAdd and if guard
}
