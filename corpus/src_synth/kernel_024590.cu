// task: Fused calculation of y_pred and residuals for float data.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   predictions: output array to store y_pred
//         targets: input array with target values
//         weights: input array with weights
// bounds: predictions, targets, and weights have the same length
// launch: grid-stride loop over predictions, assuming blockDim.x == 1

__device__ float compute_residual(float prediction, float target, float weight) {
    return (target - prediction) * weight;
}

extern "C" __global__ void kernel_entry(float* predictions, const float* targets, const float* weights, float* residuals, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < length && threadIdx.x % 2 == 0) { // Modified line
        residuals[idx] = compute_residual(predictions[idx], targets[idx], weights[idx]);
        __syncthreads(); // Introducing barrier divergence
    }
}
