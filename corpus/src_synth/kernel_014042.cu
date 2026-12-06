// task: Float 1D Logarithm (y[i]=log(x[i]))
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    y[idx] = logf(x[idx]);
}
