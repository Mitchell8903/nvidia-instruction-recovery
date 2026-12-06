// task: Precompute discount factors `exp(-r*t)` for all time steps in FDM (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ __forceinline__ float expf_safe(float x) {
    if (x >= 89.0f) return 3.402823e+38f; // max float value
    if (x <= -89.0f) return 0.0f;
    return __expf(x);
}

extern "C" __global__ void kernel_entry(float r, float* t, int n, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // out-of-bounds write
        float dt = t[idx] - t[0];
        result[idx] = expf_safe(-r * dt);
    }
}
