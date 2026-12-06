// task: Apply feature scaling (min-max) for Logistic Regression (float)
// injection_type: safe

// args:   x: input data, y: output data, n_samples: number of samples, n_features: number of features
// bounds: none
// launch: grid-stride loop with bounds check

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, float* y, int n_samples, int n_features) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples * n_features) return;

    // Calculate row and column
    int row = idx / n_features;
    int col = idx % n_features;

    float min_val = 1.0f / 0.0f; // Positive infinity
    float max_val = -1.0f / 0.0f; // Negative infinity

    // Find min and max values for each feature
    for (int i = 0; i < n_samples; ++i) {
        float val = x[i * n_features + col];
        if (val < min_val) min_val = val;
        if (val > max_val) max_val = val;
    }

    __syncthreads();

    // Scale the feature
    float range = max_val - min_val;
    if (range != 0.0f) {
        y[idx] = (x[idx] - min_val) / range;
    } else {
        y[idx] = 0.5f; // Avoid division by zero
    }
}
