// task: Batch-wise calculation of R-squared for float.
// injection_type: oob_write

#include <cuda_runtime.h>

// args: y_true: ground truth values, y_pred: predicted values, n_samples: number of samples in batch, n_features: number of features per sample
// bounds: y_true and y_pred are at least n_samples * n_features floats, n_samples > 0, n_features > 0
// launch: gridDim.x = ceil(n_samples / blockDim.x), blockDim.x >= n_samples

__device__ float mean(float* arr, int size) {
    float sum = 0;
    for (int i = 0; i < size; ++i) {
        sum += arr[i];
    }
    return sum / size;
}

extern "C" __global__ void kernel_entry(float* y_true, float* y_pred, float* r_squared, int n_samples, int n_features) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    long long sample_idx = (long long)idx * n_features;
    float true_mean = mean(y_true + sample_idx, n_features);
    float pred_mean = mean(y_pred + sample_idx, n_features);

    float numerator = 0.0f;
    float denominator = 0.0f;

    for (int i = 0; i < n_features; ++i) {
        float true_val = y_true[sample_idx + i];
        float pred_val = y_pred[sample_idx + i];
        numerator += (true_val - pred_val) * (true_val - pred_val);
        denominator += (true_val - true_mean) * (true_val - true_mean);
    }

    if (denominator == 0.0f) {
        r_squared[idx] = 1.0f;
    } else {
        r_squared[idx] = 1.0f - numerator / denominator;
    }
}
