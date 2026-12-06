// task: Refine Slice Sampling interval using shrinkage procedure (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: input float array
// bounds: x is a valid pointer, len > 0, stride > 0
// launch: grid stride loop, linear memory access

__device__ float shrinkage(float x, float lambda) {
    return (fabsf(x) - lambda) * copysignf(1.0f, x);
}

extern "C" __global__ void kernel_entry(float* x, float lambda, int len, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        x[idx * stride] = shrinkage(x[idx * stride], lambda);
    }
}
