// task: FEM global assembly with atomic additions for mixed precision (float to double)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, double* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change to out-of-bounds read
        double value = static_cast<double>(x[idx]);
        atomicAdd(&y[idx], value);
    }
}
