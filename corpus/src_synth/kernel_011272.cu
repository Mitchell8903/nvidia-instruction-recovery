// task: Compute element-wise minimum of two double vectors.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* a, double* b, double* c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) { // Modify: change '<' to '<='
        c[idx] = min(a[idx], b[idx]);
    }
}
