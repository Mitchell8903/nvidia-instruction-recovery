// task: Fit track parameters using a least squares method with weighting (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input data points, y: output data points, weights: weight for each point, params: output parameters
// bounds: x and y have at least 2 elements, weights are non-negative
// launch: gridDim.x * blockDim.x must be at least the number of data points (2)

extern "C" __global__ void kernel_entry(float* x, float* y, float* weights, float* params) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2) return;

    // Shared memory for accumulation
    extern __shared__ float shared_data[];
    float sum_x = 0.0f, sum_y = 0.0f, sum_wx = 0.0f, sum_wy = 0.0f, sum_wxx = 0.0f, sum_wxy = 0.0f;

    // Load data into shared memory
    if (idx == 0) {
        shared_data[0] = x[idx];
        shared_data[1] = y[idx];
        shared_data[2] = weights[idx];
    } else if (idx == 1) {
        shared_data[3] = x[idx];
        shared_data[4] = y[idx];
        shared_data[5] = weights[idx];
    }

    __syncthreads();

    // Accumulate data
    sum_x += shared_data[0];
    sum_y += shared_data[1];
    sum_wx += shared_data[2] * shared_data[0];
    sum_wy += shared_data[2] * shared_data[1];
    sum_wxx += shared_data[2] * shared_data[0] * shared_data[0];
    sum_wxy += shared_data[2] * shared_data[0] * shared_data[1];

    __syncthreads();

    // Calculate parameters
    params[0] = (sum_wy * sum_x - sum_wx * sum_y) / (sum_wxx * sum_x - sum_wx * sum_wx);
    params[1] = (sum_wxx * sum_y - sum_wx * sum_wy) / (sum_wxx * sum_x - sum_wx * sum_wx);
}
