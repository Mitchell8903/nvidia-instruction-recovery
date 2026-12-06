// task: Compute portfolio P&L (double) by summing weighted asset returns.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   weights: pointer to weights array of doubles
//         returns: pointer to returns array of doubles
//         num_assets: number of assets, must be positive
// bounds: weights and returns arrays have at least num_assets elements each
// launch: block size up to 256 is recommended

__device__ double weighted_sum(double* weights, double* returns, int num_assets) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_assets) return 0.0;

    __shared__ double shared_weights[256];
    __shared__ double shared_returns[256];

    shared_weights[threadIdx.x] = weights[idx];
    shared_returns[threadIdx.x] = returns[idx];
    // Move barrier inside divergent branch
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    double sum = shared_weights[threadIdx.x] * shared_returns[threadIdx.x];
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum += shared_weights[threadIdx.x + s] * shared_returns[threadIdx.x + s];
        }
        __syncthreads();
    }

    return sum;
}

extern "C" __global__ void kernel_entry(double* weights, double* returns, int num_assets, double* result) {
    if (threadIdx.x == 0) {
        *result = weighted_sum(weights, returns, num_assets);
    }
}
