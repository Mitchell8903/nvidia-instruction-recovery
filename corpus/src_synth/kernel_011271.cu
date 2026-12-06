// task: Compute element-wise maximum of two float vectors.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, const float* a, const float* b, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    out[idx] = fmaxf(a[idx], b[idx]); // OOB write: change to `out[idx + 1]`
}
