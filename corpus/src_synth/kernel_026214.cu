// task: Evaluate log-likelihood for a Bayesian robust inference model (float, Huber loss)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float huber_loss(float y_pred, float y_true, float threshold) {
    float diff = y_true - y_pred;
    if (diff < -threshold) {
        return threshold * (threshold + diff);
    } else if (diff > threshold) {
        return threshold * (threshold - diff);
    } else {
        return 0.5f * diff * diff;
    }
}

extern "C" __global__ void kernel_entry(float* y, int n, float threshold, float* weights, float* likelihoods) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Introduce out-of-bounds write
        likelihoods[idx] = log(weights[idx]) - huber_loss(y[idx], 0.0f, threshold);
    }
}
