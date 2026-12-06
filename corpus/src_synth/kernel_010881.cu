// task: Calculate Marginal VaR (float, finite difference approximation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   value: float, the current portfolio value
// bounds: value is a non-negative float
// launch: min blockDim.x = 1
extern "C" __global__ void kernel_entry(float *output, const float *value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x) return;

    float delta = 0.01f; // finite difference step size
    float value_up = (*value) * (1 + delta);
    float value_down = (*value) * (1 - delta);

    output[idx] = (value_up - value_down) / (2 * delta); // Race condition here
}
