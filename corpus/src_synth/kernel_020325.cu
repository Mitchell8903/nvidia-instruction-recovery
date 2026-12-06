// task: Generate a 2D phase diagram data point (float, thermodynamic integration at fixed P, T)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *result, int n, float p, float t) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Example computation: result[i] = sin(p) * cos(t)
    result[idx] = __sinf(p) * __cosf(t);
}
