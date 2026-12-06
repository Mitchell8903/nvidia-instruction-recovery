// task: Compute gradient of ReLU (dY/dX for X=max(0,X))
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   X (input values), Y (output values), dY (gradient of output)
// bounds: X and Y must have the same dimensions, each dimension must be at least 1.
// launch: grid-stride loop with blockDim.x threads per block.

__device__ float relu_derivative(float x) {
    return x > 0.0f ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(float* X, float* Y, float* dY, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        long long y_idx = idx / width;
        long long x_idx = idx % width;
        float value = X[idx];
        float derivative = relu_derivative(value);
        dY[idx] = Y[y_idx] * derivative; // WAW race here
        dY[idx] += 1.0f; // Introduce another write to the same address
    }
}
