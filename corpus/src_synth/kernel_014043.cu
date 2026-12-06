// task: Float 1D Square Root (y[i]=sqrt(x[i]))
// injection_type: safe

#include <cuda_runtime.h>

__device__ float safe_sqrt(float x) {
    return sqrtf(x);
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    y[idx] = safe_sqrt(x[idx]);
}
