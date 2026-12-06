// task: Update Kalman filter state and covariance (double, matrix-vector ops)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* state,
    double* covariance,
    const double* measurement,
    const double* kalman_gain,
    int n_state,
    int n_measurements) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_state) return;

    __shared__ double local_state[16];
    __shared__ double local_covariance[256];

    // Load state and covariance to shared memory
    for (int i = 0; i < n_state && i * blockDim.x + threadIdx.x < n_state; ++i) {
        local_state[i] = state[idx * n_state + i];
    }
    __syncthreads();

    for (int j = 0; j < n_state && j * blockDim.x + threadIdx.x < n_state; ++j) {
        int offset = idx * n_state + j;
        double sum = 0.0;
        for (int k = 0; k < n_measurements; ++k) {
            sum += kalman_gain[offset * n_measurements + k] * measurement[k];
        }
        local_covariance[j] = covariance[offset] + sum;
    }
    __syncthreads();

    // Write back to global memory
    for (int i = 0; i < n_state && i * blockDim.x + threadIdx.x < n_state; ++i) {
        state[idx * n_state + i] = local_state[i];
        covariance[idx * n_state + i] = local_covariance[i];
    }
}
