// task: Lookahead optimizer step (fast_weights = slow_weights + alpha * (fast_weights - slow_weights))
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   fast_weights [in/out]: Pointer to the array of fast weights
//         slow_weights [in]: Pointer to the array of slow weights
//         alpha [in]: Scalar value for the update step
// bounds: The arrays fast_weights and slow_weights must have the same size.
// launch: The grid and block dimensions should be such that each thread updates one element of the arrays.

__device__ void updateFastWeights(float* fast_weights, const float* slow_weights, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        // __syncthreads();
        fast_weights[idx] += alpha * (fast_weights[idx] - slow_weights[idx]);
        // __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(float* fast_weights, const float* slow_weights, float alpha) {
    updateFastWeights(fast_weights, slow_weights, alpha);
}
