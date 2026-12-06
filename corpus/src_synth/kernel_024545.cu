// task: Calculate gradient for logistic regression (∂LogLoss/∂w_j) for double data.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   y_true: [n_samples, 1] - True labels (0 or 1)
//        y_pred: [n_samples, 1] - Predicted probabilities
//        weights: [n_features, 1] - Model parameters
//        gradient: [n_features, 1] - Output gradient for each weight
// bounds: n_samples > 0, n_features > 0
// launch: (1, 1), grid size to match the number of features
extern "C" __global__ void kernel_entry(const double* y_true, const double* y_pred, const double* weights, double* gradient) {
    int feature_idx = blockIdx.x;
    
    // Shared memory for weights and gradient
    __shared__ double s_weights[1];
    __shared__ double s_gradient[1];
    
    if (threadIdx.x == 0) {
        s_weights[0] = weights[feature_idx];
        s_gradient[0] = 0.0;
    }
    __syncthreads();
    
    // Bounds check for y_true and y_pred
    int sample_idx = threadIdx.x + blockIdx.y * blockDim.x;
    if (sample_idx >= blockDim.y) return;
    
    double pred = y_pred[sample_idx];
    double label = y_true[sample_idx];
    
    // Calculate gradient component for this feature and sample
    double term1 = -label / pred;
    double term2 = (1.0 - label) / (1.0 - pred);
    s_gradient[0] += (term1 + term2) * s_weights[0]; // Change: remove bounds check
    __syncthreads();
    
    // Reduce the gradient component across threads
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_gradient[0] += s_gradient[threadIdx.x + stride];
        }
        __syncthreads();
    }
    
    // Write the result to global memory
    if (threadIdx.x == 0) {
        gradient[feature_idx] = s_gradient[0]; // Change: shift index by +1
    }
}
