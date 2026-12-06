// task: ADMM reconstruction, float, regularization term gradient calculation with shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input data, y: output data, r: regularization parameter
// bounds: 0 <= i < W * H, 0 <= j < C
// launch: blockDim.x = 16, blockDim.y = 16, blockDim.z = C, gridDim.x = (W + 15) / 16, gridDim.y = (H + 15) / 16, gridDim.z = 1

extern "C" __global__ void kernel_entry(float* x, float* y, float* r, int W, int H, int C) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int idx = i * C + j;

    __shared__ float shared_x[16][17];
    __shared__ float shared_y[16][17];

    // Load data into shared memory
    if (i < W && j < C) {
        shared_x[threadIdx.y][threadIdx.x] = x[idx];
    }
    if (i + 1 < W && j < C) {
        shared_x[threadIdx.y][threadIdx.x + 16] = x[idx + W]; // Out-of-bounds write here
    }
    if (j < H) {
        shared_y[threadIdx.y][threadIdx.x] = y[idx];
    }
    if (j + 1 < H) {
        shared_y[threadIdx.y + 16][threadIdx.x] = y[idx + C * W];
    }

    __syncthreads();

    // Initialize gradient
    float grad = 0.0f;

    // Compute regularization term gradient
    for (int k = 0; k < C; ++k) {
        if (i < W && j < H) {
            const int x_idx = i * C + k;
            const int y_idx = j * C + k;
            grad += r[k] * shared_x[threadIdx.y][threadIdx.x] * shared_y[threadIdx.y][threadIdx.x];
        }
    }

    __syncthreads();

    // Store gradient back to output
    if (i < W && j < H) {
        y[idx] = grad;
    }
}
