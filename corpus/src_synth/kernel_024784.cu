// task: Calculate residuals for time series regression (e.g., ARIMA errors, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data_in: input time series data, size N
//         model_out: model predictions, size N
//         residuals: output residuals, size N
// bounds: N > 0
// launch: grid-stride loop over N elements

__device__ float calculate_residual(float data, float model) {
    return data - model;
}

extern "C" __global__ void kernel_entry(const float* data_in, const float* model_out, float* residuals, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Injected out-of-bounds read by weakening the bounds check
        residuals[idx] = calculate_residual(data_in[idx], model_out[idx]);
    }
}
