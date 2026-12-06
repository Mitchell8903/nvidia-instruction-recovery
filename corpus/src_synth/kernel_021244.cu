// task: Compute the weighted average of multiple Q-value estimates (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   q_values: pointer to array of Q-value estimates, weights: pointer to array of weights, num_values: number of values, result: pointer to store the weighted average
// bounds: q_values and weights arrays must be at least num_values long, num_values > 0
// launch: gridDim.x * blockDim.x >= num_values
extern "C" __global__ void kernel_entry(float* q_values, float* weights, int num_values, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_values) {
        float weighted_sum = 0.0f;
        for (int i = 0; i <= num_values; ++i) { // Out-of-bounds read here
            __syncthreads();
            if (i == idx) {
                weighted_sum = q_values[i] * weights[i];
            }
            __syncthreads();
        }
        atomicAdd(result, weighted_sum);
    }
}
