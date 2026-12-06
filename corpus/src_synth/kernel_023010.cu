// task: Initialize pBest positions (double) by copying current positions, using `float4` for vector access.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* pBest, const double* positions, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float4 pos4 = make_float4(
        static_cast<float>(positions[2 * idx]),
        static_cast<float>(positions[2 * idx + 1]),
        0.0f,
        0.0f
    );

    pBest[2 * idx] = pos4.x;
    pBest[2 * idx + 1] = pos4.y;
}
