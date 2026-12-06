// task: Layer Normalization, float32, applying bias and scale.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input data (float*), shape: (batch_size, num_features), gamma: scale (float*), beta: bias (float*), y: output data (float*)
// bounds: batch_size > 0, num_features > 0
// launch: gridDim.x * blockDim.x == batch_size, gridDim.y * blockDim.y == num_features

extern "C" __global__ void kernel_entry(float* x, const int* shape, float* gamma, float* beta, float* y) {
    const int batch_size = shape[0];
    const int num_features = shape[1];

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= batch_size || idy >= num_features) return;

    __shared__ float shared_mean, shared_var;
    shared_mean = 0.0f;
    shared_var = 0.0f;

    for (int i = threadIdx.x; i < batch_size; i += blockDim.x) {
        const int input_idx = idy * batch_size + i;
        shared_mean += x[input_idx];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        shared_mean /= batch_size;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < batch_size; i += blockDim.x) {
        const int input_idx = idy * batch_size + i;
        const float diff = x[input_idx] - shared_mean;
        shared_var += diff * diff;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        shared_var /= batch_size;
        shared_var += 1e-5f; // epsilon for numerical stability
        shared_var = 1.0f / sqrt(shared_var);
    }
    __syncthreads();

    const int output_idx = idy * batch_size + idx;
    y[output_idx] = (x[output_idx] - shared_mean) * shared_var * gamma[idy] + beta[idy];
}
