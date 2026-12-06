// task: Calculate squared error for value function target (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float squared_error(float pred, float targ) {
    return (pred - targ) * (pred - targ);
}

extern "C" __global__ void kernel_entry(float* preds, float* tgts, float* errors, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    //if (idx >= n) return;  // Remove this bounds guard
    errors[idx] = squared_error(preds[idx], tgts[idx]);
}
