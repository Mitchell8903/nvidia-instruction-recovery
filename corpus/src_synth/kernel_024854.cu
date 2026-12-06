// task: Calculate square root of each element in a double vector.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double sqrt_approx(double x) {
    const int iter = 8;
    double y = x;
    for (int i = 0; i < iter; ++i) {
        y = (y + x / y) * 0.5;
    }
    return y;
}

extern "C" __global__ void kernel_entry(double* vec, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Vulnerability: out-of-bounds read
        vec[idx] = sqrt_approx(vec[idx]);
    }
}
