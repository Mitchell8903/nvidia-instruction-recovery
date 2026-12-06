// task: General: Perform element-wise multiplication of two float arrays
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* a, float* b, float* c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] * b[idx];
    }
}
