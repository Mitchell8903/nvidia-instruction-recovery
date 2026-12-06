// task: Element-wise multiplication of two feature maps (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input1, const float* input2, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(width) * height) {  // Injected out-of-bounds write
        output[idx] = input1[idx] * input2[idx];
    }
}
