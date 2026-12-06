// task: Calculate F-statistic for overall significance of a linear regression model (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* X, float* y, float* intercept, float* slope, int* n_samples) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= *n_samples) return;

    // Calculate predicted value
    float predicted = (*intercept) + (*slope) * X[thread_id];

    // Calculate residual
    float residual = y[thread_id] - predicted;

    // Shared memory for sum calculations
    __shared__ float shared_residuals[256];
    int tid = threadIdx.x;
    shared_residuals[tid] = residual * residual;
    __syncthreads();

    // Reduction to find the sum of squared residuals
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_residuals[tid] += shared_residuals[tid + s];
        }
        __syncthreads();
    }

    // Write the partial sum to global memory
    atomicAdd(n_samples, shared_residuals[0]); // Injected line: removed atomic
}
