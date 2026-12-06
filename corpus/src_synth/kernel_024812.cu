// task: Compute deviance residuals for Generalized Linear Models (GLMs) (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   y - input data (float), n - number of elements, lambda - regularization parameter (float)
// bounds: n > 0
// launch: grid-stride loop

__device__ float deviance_residual(float y, float pred) {
    return y * logf(y / pred) + (1.0f - y) * logf(1.0f - y / pred);
}

extern "C" __global__ void kernel_entry(float* y, float* pred, float lambda, float* residuals, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(n)) return; // Injected oob_read vulnerability

    residuals[idx] = deviance_residual(y[idx], pred[idx]);
}
