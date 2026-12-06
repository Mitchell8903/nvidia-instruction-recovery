// task: Batched point doubling on twisted Edwards curve.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   P - Pointer to input points (2D array), N - Number of points, C - Curve parameters (a, d)
// bounds: N > 0, C[0] == a, C[1] == d
// launch: 1 block per point, 32 threads per block

__device__ __forceinline__ float edwards_x(float x, float y, float a) {
    return (x * x - y * y * a) / (2.0f * x * y);
}

__device__ __forceinline__ float edwards_y(float x, float y, float d) {
    return (y * y - x * x * d) / (2.0f * x * y);
}

extern "C" __global__ void kernel_entry(float* P, int N, const float* C) {
    const int idx = blockIdx.x;
    if (idx >= N) return;

    float x1 = P[idx * 4 + 0];
    float y1 = P[idx * 4 + 1];
    float a = C[0];
    float d = C[1];

    float x2 = edwards_x(x1, y1, a);
    float y2 = edwards_y(x1, y1, d);

    if (threadIdx.x < 16) { __syncthreads(); } // Introducing barrier divergence

    P[idx * 4 + 2] = x2;
    P[idx * 4 + 3] = y2;
}
