// task: Calculate L2 regularization gradient (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   weights: pointer to model parameters, n: number of parameters, regularization_lambda: regularization parameter
// bounds: weights must be allocated on device with at least n floats
// launch: 1D block and grid size such that blockDim.x * blockIdx.x covers all indices up to n-1

__device__ float l2_norm(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(float* weights, float regularization_lambda, float* gradients, int n) {
    long long index = threadIdx.x + blockIdx.x * blockDim.x;

    if (index >= n) {
        return;
    }

    __shared__ float shared_weights[256];
    shared_weights[threadIdx.x] = 0.0f;

    // Load data into shared memory
    shared_weights[threadIdx.x] = weights[index];

    // Compute L2 regularization gradient
    gradients[index] = shared_weights[threadIdx.x] * regularization_lambda;

    __syncthreads();
}
