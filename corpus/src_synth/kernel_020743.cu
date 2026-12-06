// task: L2 regularization gradient addition
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   weights: input weights tensor [float*], grad_out: output gradients tensor [float*], lambda: regularization parameter [float]
// bounds: weights and grad_out have same dimensions
// launch: grid-stride loop over elements of weights and grad_out

__device__ float calc_l2_norm(float weight, float grad) {
    return weight * grad;
}

extern "C" __global__ void kernel_entry(float* weights, float* grad_out, float lambda, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {  // Remove the bounds check
        __shared__ float shared_weight[256];
        __shared__ float shared_grad[256];

        shared_weight[threadIdx.x] = weights[idx];
        shared_grad[threadIdx.x] = grad_out[idx];  // Shift write index by +1
        __syncthreads();

        float regularization_term = calc_l2_norm(shared_weight[threadIdx.x], lambda);
        shared_grad[threadIdx.x] += regularization_term;
        __syncthreads();

        if (threadIdx.x < 256) {
            weights[idx] = shared_weight[threadIdx.x];
            grad_out[idx + 1] = shared_grad[threadIdx.x];  // Shift write index by +1
        }
    }
}
