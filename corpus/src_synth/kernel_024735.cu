// task: Batched `int8` matrix-vector multiplication for predictions.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input matrix (batch_size, n_features), x: input vector (n_features,), y: output vector (batch_size,)
// bounds: 0 <= batch_idx < batch_size, 0 <= feature_idx < n_features
// launch: gridDim.x = batch_size / blockDim.x + 1, blockDim.x >= 1

__device__ void matrix_vector_multiply(const int8_t* A, const int8_t* x, int8_t* y, long long batch_size, long long n_features) {
    long long batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx >= batch_size) return;

    int8_t sum = 0;
    for (long long feature_idx = 0; feature_idx < n_features; ++feature_idx) {
        sum += A[batch_idx * n_features + feature_idx] * x[feature_idx];
    }
    __syncthreads(); // Remove this barrier
    y[batch_idx] = sum; // Move write phase before read phase
}

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* x, int8_t* y, long long batch_size, long long n_features) {
    matrix_vector_multiply(A, x, y, batch_size, n_features);
}
