// task: Compute weights for IRLS based on residuals from previous iteration (Huber loss, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x [input data], y [target data], r [residuals], w [weights], n [number of elements]
// bounds: n > 0, all pointers are valid
// launch: minimum of 1 block with 1 thread

__device__ float huber(float residual, float delta) {
    if (fabs(residual) < delta)
        return 1.0f;
    else
        return delta / fabs(residual);
}

extern "C" __global__ void kernel_entry(const float* x, const float* y, float* r, float* w, int n, float delta) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Out-of-bounds read here
        float residual = y[idx] - x[idx];
        w[idx] = huber(residual, delta);
    }
}
