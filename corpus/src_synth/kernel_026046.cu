// task: Compute log-prior for weights in Bayesian Neural Network (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   w: pointer to weights array, n: number of elements in weights array
// bounds: n > 0, w points to valid double data
// launch: threads per block = 256, blocks per grid = (n + 255) / 256

__device__ double log_prior(double weight) {
    return -weight * weight; // Example prior: L2 penalty
}

extern "C" __global__ void kernel_entry(double* w, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ double shared_weights[256];
    shared_weights[threadIdx.x] = w[idx];
    __syncthreads();

    if (threadIdx.x == 0) {
        double log_prior_sum = 0.0;
        for (int i = 0; i < blockDim.x; ++i) {
            log_prior_sum += log_prior(shared_weights[i]);
        }
        atomicAdd((double*)w, -log_prior_sum); // Apply log-prior as a penalty
    }
}
