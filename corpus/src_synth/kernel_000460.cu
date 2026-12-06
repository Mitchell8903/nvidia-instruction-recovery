// task: Vector AXPY (Y[i]=alpha*X[i]+Y[i]) for large vectors using grid-stride loop float
// injection_type: safe

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(const float* X, const float* Y, float alpha, float* Z, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        Z[idx] = clamp(alpha * X[idx] + Y[idx], -100.0f, 100.0f);
    }
}
