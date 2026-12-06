// task: Fused affine transform and ReLU activation (y = relu(Ax + b)) for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: pointer to input data, x: pointer to weights, b: pointer to bias, y: pointer to output data
// bounds: A and x must be of size rows*cols, b must be of size cols, y must be of size rows
// launch: 1D grid-stride loop with blockDim.x * gridDim.x threads
extern "C" __global__ void kernel_entry(const float* A, const float* x, const float* b, float* y) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= gridDim.y * blockDim.y) return;

    long long col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= gridDim.x * blockDim.x) return;

    __shared__ float shared_A[128];
    __shared__ float shared_x[128];

    int idx = row * 128 + col;
    if (col < 128) {
        shared_A[col] = A[idx];
        shared_x[col] = x[col];
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < 128; ++i) {
        sum += shared_A[i] * shared_x[i];
    }

    // WAW data race vulnerability: remove the if (col == 0) guard
    y[row] = fmax(0.0f, sum + b[row]);
}
