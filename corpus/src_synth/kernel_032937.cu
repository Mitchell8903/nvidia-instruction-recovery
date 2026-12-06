// task: Calculate the real part of each complex amplitude (float, element-wise, from complex<float>)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float real_part(float2 z) {
    return z.x;
}

extern "C" __global__ void kernel_entry(float* output, const float2* input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = real_part(input[idx]);
}
