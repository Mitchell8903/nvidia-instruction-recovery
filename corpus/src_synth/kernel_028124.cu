// task: Adaptive echo cancellation using NLMS algorithm (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float nlms_filter(float *x, float *y, float *w, int n, float mu) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x_k = 0.0f;
    float y_k = 0.0f;
    float error = 0.0f;

    __shared__ float shared_x[256];
    __shared__ float shared_y[256];

    // Load data into shared memory
    int sm_index = threadIdx.x;
    if (idx < n) {
        shared_x[sm_index] = x[idx];
        shared_y[sm_index] = y[idx];
    }
    __syncthreads();

    // Compute filter output and error
    for (int i = 0; i < idx + 1; ++i) {
        if (idx >= i) {
            x_k += w[i] * shared_x[idx - i];
        }
    }

    error = y_k - x_k;

    // Remove the sync here to introduce WAR race
    // __syncthreads();

    // Update weights
    for (int i = 0; i < idx + 1; ++i) {
        if (idx >= i) {
            w[i] += mu * error * shared_x[idx - i];
        }
    }

    __syncthreads();

    return error;
}

extern "C" __global__ void kernel_entry(float *x, float *y, float *w, int n, float mu) {
    nlms_filter(x, y, w, n, mu);
}
