// task: Calculate forecast error (MAPE, float, element-wise division and sum).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *actuals, float *forecasts, float *errors, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Avoid division by zero
    errors[idx] = (actuals[idx] == 0.0f || forecasts[idx] == 0.0f) ? 0.0f : fabs((actuals[idx] - forecasts[idx]) / actuals[idx]);
}
