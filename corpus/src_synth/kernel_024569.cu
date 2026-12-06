// task: Compute weighted residuals (sqrt(weights) * (y_true - y_pred)) for float data.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* weights,
    const float* y_true,
    const float* y_pred,
    float* residuals,
    int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_elements) {  // Change to allow out-of-bounds access
        residuals[idx] = sqrt(weights[idx]) * (y_true[idx] - y_pred[idx]);
    }
}
