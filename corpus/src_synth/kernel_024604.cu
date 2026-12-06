// task: Compute gradient for batched Lasso regression (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* d_input - Input data of size [batch_size * features]
//         float* d_labels - Labels of size [batch_size]
//         float lambda   - Regularization parameter
//         float* d_grad  - Gradient to be computed, output of size [features]
// bounds: batch_size > 0, features > 0
// launch: grid-stride loop over all features, use one block per feature

extern "C" __global__ void kernel_entry(float* d_input, float* d_labels, float lambda, float* d_grad) {
    const int feature_idx = blockIdx.x;

    if (feature_idx >= blockDim.x) return;

    long long batch_size = gridDim.y * blockDim.y;
    long long features = gridDim.z * blockDim.z;

    __shared__ float grad_sh[256];
    grad_sh[threadIdx.x] = 0.0f;
    __syncthreads();

    for (long long i = blockIdx.y * blockDim.y + threadIdx.y; i <= batch_size; i += blockDim.y * gridDim.y) { // changed '<' to '<='
        if (i >= batch_size) break;

        float input_value = d_input[i * features + feature_idx]; // no change here
        float label = d_labels[i]; // no change here

        if (input_value > 0.0f) {
            grad_sh[threadIdx.x] -= (input_value - lambda);
        } else if (input_value < 0.0f) {
            grad_sh[threadIdx.x] -= (input_value + lambda);
        }
    }

    __syncthreads();

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (threadIdx.y < s) {
            grad_sh[threadIdx.y] += grad_sh[threadIdx.y + s];
        }
        __syncthreads();
    }

    if (threadIdx.y == 0) {
        atomicAdd(&d_grad[feature_idx], grad_sh[0]);
    }
}
