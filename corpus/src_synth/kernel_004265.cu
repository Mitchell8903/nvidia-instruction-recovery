// task: Graph spectral embedding: eigenvector calculation (float vector)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, float* y, int n, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = x[idx];
    }
}
