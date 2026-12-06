// task: Midpoint Rule for double hyperbolic tangent (tanh(x)) with global atomic sum with vector loads
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float tanh_interp(float x) {
    const float a = 0.7615941559f;
    return (2.0f * a / M_PI) * atan(x * M_PI / (2.0f * a));
}

extern "C" __global__ void kernel_entry(float* output, float* input1, float* input2, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < 256; ++i) { // grid-stride loop
        const int index = idx + i * blockDim.x * gridDim.x;
        if (index >= n) break;

        const float x1 = input1[index]; // Out-of-bounds read
        const float x2 = input2[index];

        sum += tanh_interp((x1 + x2) / 2.0f);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&output[blockIdx.x], sum);
    }
}
