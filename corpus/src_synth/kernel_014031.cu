// task: Float 1D Element-wise Divide
// injection_type: safe

#include <cuda_runtime.h>

__device__ float safe_divide(float a, float b) {
    return b == 0.0f ? 0.0f : a / b;
}

extern "C" __global__ void kernel_entry(float *out, const float *in1, const float *in2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        out[idx] = safe_divide(in1[idx], in2[idx]);
    }
}
