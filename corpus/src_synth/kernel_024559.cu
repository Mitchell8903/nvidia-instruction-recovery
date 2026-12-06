// task: Update weights for online linear regression with double data.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x (input features), y (target values), w (weights), lr (learning rate)
// bounds: x, y, and w must have the same size n; lr is a scalar
// launch: gridDim.x = 1, blockDim.x = n

__device__ double dot_product(double* x, double* y, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* x, double* y, double* w, double lr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    double prediction = dot_product(x, &w[0], n);
    double error = prediction - y[idx];
    double update = lr * error * x[idx];

    __shared__ double shared_w[256];
    if (threadIdx.x < 256) {
        shared_w[threadIdx.x] = w[idx];
    }
    // Removed __syncthreads() here

    if (idx < 256) {
        shared_w[threadIdx.x] += update;
    }
    __syncthreads();

    if (threadIdx.x < n) {
        w[idx] = shared_w[threadIdx.x];
    }
}
