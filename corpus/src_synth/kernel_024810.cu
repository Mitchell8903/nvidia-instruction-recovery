// task: Generate predicted values with confidence intervals for a single linear regression model (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   predictions: output array for predicted values, [out]
//         conf_intervals: output array for confidence intervals, [out]
//         input_data: input data points, [in]
//         coefficients: linear regression model coefficients, [in]
// bounds: predictions and conf_intervals must have the same size
// launch: grid-stride loop over data points
extern "C" __global__ void kernel_entry(float* predictions, float* conf_intervals, const float* input_data, const float* coefficients) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_features = 2; // Example: y = mx + c

    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ float shared_input[1];
    shared_input[threadIdx.x] = input_data[idx];

    float prediction = 0.0f;
    for (int i = 0; i < n_features; ++i) {
        prediction += coefficients[i * blockDim.x + threadIdx.x] * shared_input[(i + 1) % blockDim.x];
    }
    predictions[idx] = prediction;

    // Race introduced here: missing __syncthreads()
    float var = 0.5f; // Example variance
    conf_intervals[idx] = 2 * sqrt(var);
}
