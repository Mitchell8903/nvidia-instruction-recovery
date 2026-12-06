// task: Per-bus frequency deviation calculation (df = (d_delta/dt)/(2*pi), float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float safeDiv(float num, float denom) {
    return denom == 0.0f ? 0.0f : num / denom;
}

extern "C" __global__ void kernel_entry(float* d_df, const float* d_delta, float dt, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(n)) return;

    float delta = d_delta[idx];
    float df = safeDiv(delta, dt);
    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    df /= 2.0f * M_PI;

    d_df[idx] = df;
}
