// task: Compute power x^y (float) for an array of bases and a constant exponent using __powf.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    y[idx] = __powf(x[idx + 1], 2.0f); // Shift read index by +1
}
