// task: Compute log-prior for robustness parameter (float, exponential)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   robust_param: float - Robustness parameter to compute log-prior for
// bounds: robust_param is a valid floating-point number
// launch: Any positive grid and block size

extern "C" __global__ void kernel_entry(float* robust_param, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        // Introduce out-of-bounds read by removing the bounds guard
        float prior = -(*robust_param);
        *result = prior;
    }
}
