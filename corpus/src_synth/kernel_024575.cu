// task: Initialize Adam optimizer moments (m, v) to zeros for float weights.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* weights, float* m, float* v, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    m[idx] = 0.0f;
    v[idx] = 0.0f;
}
