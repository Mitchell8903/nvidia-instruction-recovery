// task: Layer Normalization (half)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input data, float* output: Output data, float* gamma: Scale factor, float* beta: Shift factor, int rows: Number of rows, int cols: Number of columns
// bounds: input and output must have at least rows * cols elements. gamma and beta must have at least cols elements.
// launch: gridDim.x = (cols + 255) / 256, blockDim.x = 256

extern "C" __global__ void kernel_entry(float* input, float* output, float* gamma, float* beta, int rows, int cols) {
    const int row_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_id >= rows) return;

    // Compute mean and variance
    float sum = 0.0f;
    float square_sum = 0.0f;
    for (int col_id = 0; col_id < cols; ++col_id) {
        const int idx = row_id * cols + col_id;
        sum += input[idx];
        square_sum += input[idx] * input[idx];
    }
    __syncthreads();

    // Broadcast mean and variance
    float mean, var;
    if (threadIdx.x == 0) {
        mean = sum / cols;
        var = square_sum / cols - mean * mean;
    }
    if (threadIdx.x < 256) { __syncthreads(); }  // Introduce barrier divergence
    mean = __shfl_sync(0xFFFFFFFF, mean, 0);
    var = __shfl_sync(0xFFFFFFFF, var, 0);

    // Normalize and scale
    for (int col_id = 0; col_id < cols; ++col_id) {
        const int idx = row_id * cols + col_id;
        float normalized_value = (input[idx] - mean) / sqrt(var + 1e-6f);
        output[idx] = gamma[col_id] * normalized_value + beta[col_id];
    }
}
