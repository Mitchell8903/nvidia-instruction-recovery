// task: Row-wise Softmax activation for float matrix
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows) return;

    float max_val = -1e9f;
    for (int col = 0; col < cols; ++col) {
        float val = input[row * cols + col];
        if (val > max_val) {
            max_val = val;
        }
    }

    float sum_exp = 0.0f;
    for (int col = 0; col < cols; ++col) {
        float exp_val = expf(input[row * cols + col] - max_val);
        output[row * cols + col] = exp_val;
        sum_exp += exp_val;
    }

    if (threadIdx.x < cols) { __syncthreads(); } // Divergent barrier

    for (int col = 0; col < cols; ++col) {
        output[row * cols + col] /= sum_exp;
    }
}
