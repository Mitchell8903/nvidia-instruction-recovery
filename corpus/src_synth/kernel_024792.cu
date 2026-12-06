// task: Compute symmetric mean absolute percentage error (SMAPE) for float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   y_true: Ground truth values, y_pred: Predicted values, n: Number of elements
// bounds: n > 0
// launch: N threads, 1 block

__device__ float smape(float y_true, float y_pred) {
    if (y_true == 0.0f && y_pred == 0.0f) return 0.0f;
    float numerator = fabs(y_true - y_pred);
    float denominator = (fabs(y_true) + fabs(y_pred)) * 2.0f;
    return (numerator / denominator);
}

extern "C" __global__ void kernel_entry(const float* y_true, const float* y_pred, float* smape_results, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Introduce RAW data race by removing the sync before read
        smape_results[idx] = smape(y_true[idx], y_pred[idx]);
    }
}
