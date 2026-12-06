// task: Compute column-wise standard deviation of float feature matrix X.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   X (float*): Input feature matrix, row-major order.
// bounds: X has dimensions [rows][cols], where rows > 0 and cols > 0.
// launch: Kernel should be launched with at least one block per column.

__device__ float calculate_mean(float* data, int num_elements) {
    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < num_elements) {
        shared_data[tid] = data[i];
    } else {
        shared_data[tid] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        if (threadIdx.x == 0) { // Introduce barrier divergence
            __syncthreads();
        }
    }

    return shared_data[0] / num_elements;
}

__device__ float calculate_variance(float* data, int num_elements, float mean) {
    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < num_elements) {
        shared_data[tid] = (data[i] - mean) * (data[i] - mean);
    } else {
        shared_data[tid] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        if (threadIdx.x == 0) { // Introduce barrier divergence
            __syncthreads();
        }
    }

    return shared_data[0] / num_elements;
}

extern "C" __global__ void kernel_entry(float* X, float* means, float* variances, int rows, int cols) {
    int col = blockIdx.x;

    if (col >= cols) {
        return;
    }

    long long offset = col * rows;
    float mean = calculate_mean(&X[offset], rows);
    means[col] = mean;

    variances[col] = calculate_variance(&X[offset], rows, mean);
}
