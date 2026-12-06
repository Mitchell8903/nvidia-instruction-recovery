// task: Lucas-Kanade update step with L2 cache hints (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   I0: float* - input image at time t
//        I1: float* - input image at time t+1
//        x:  char*  - x-coordinates of points to update
//        y:  char*  - y-coordinates of points to update
//        u:  float* - output displacement in x-direction
//        v:  float* - output displacement in y-direction
// bounds: 0 <= x[i] < width, 0 <= y[i] < height
// launch: grid-stride loop with dynamic shared memory hint

__device__ float l2_cache_hint(float a) {
    return __ldca(&a);
}

extern "C" __global__ void kernel_entry(
    const float* I0, const float* I1,
    const char* x, const char* y,
    float* u, float* v
) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx >= gridDim.x * blockDim.x * 2) return;

    int xi = static_cast<int>(x[idx]);
    int yi = static_cast<int>(y[idx]);

    __shared__ float cache[16];

    // Load L2 cache hint
    cache[threadIdx.x] = l2_cache_hint(I0[(yi + threadIdx.y) * 8 + xi + threadIdx.x]);
    if (xi >= 0 && yi >= 0 && xi < 64 && yi < 64) {
        float I0_xy = I0[yi * 8 + xi];
        float I1_xy = I1[(yi + 1) * 8 + xi + 1];
        u[idx / 2] = (I1_xy - I0_xy) / 2.0f;
        v[idx / 2] = (I1[(yi + 1) * 8 + xi] - I0_xy) / 2.0f;
    }
}
