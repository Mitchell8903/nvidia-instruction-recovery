// task: Calculate gradient for logistic regression (∂LogLoss/∂w_j) for float data.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   y_true: true labels (float), y_pred: predicted probabilities (float), weights: model weights (float), d_weights: output gradient (float)
// bounds: y_true and y_pred must have same size, weights and d_weights must have same size as the number of features
// launch: grid-stride loop over all elements in y_true/y_pred, one thread per element

__device__ float sigmoid(float z) {
    return 1.0f / (1.0f + exp(-z));
}

extern "C" __global__ void kernel_entry(const float* y_true, const float* y_pred, const float* weights, float* d_weights, int n_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_features) return;

    // Calculate the logistic regression output
    float z = 0.0f;
    for (int i = 0; i <= n_features; ++i) { // Introduce out-of-bounds read by changing '<' to '<='
        z += weights[i] * y_pred[i];
    }

    // Compute the sigmoid function
    float s = sigmoid(z);

    // Compute the gradient ∂LogLoss/∂w_j
    d_weights[idx] = (s - y_true[idx]) * y_pred[idx];
}
