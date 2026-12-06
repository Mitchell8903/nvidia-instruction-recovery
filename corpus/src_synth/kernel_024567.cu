// task: Compute column-wise variance of float feature matrix X.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float mean(float *X, int rows) {
    float sum = 0.0f;
    for (int i = 0; i < rows; ++i) {
        sum += X[i];
    }
    return sum / rows;
}

__device__ float variance(float *X, int rows, float mean) {
    float var = 0.0f;
    for (int i = 0; i < rows; ++i) {
        var += (X[i] - mean) * (X[i] - mean);
    }
    return var / rows;
}

extern "C" __global__ void kernel_entry(float *X, float *means, float *vars, int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < cols) {
        means[col] = mean(&X[col * rows], rows);
        vars[col] = variance(&X[col * rows], rows, means[col]);
    }
}
