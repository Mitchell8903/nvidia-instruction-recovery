// task: Softmax activation (exp(x_i) / sum(exp(x_j))), float32, over last dimension.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum_exp = 0.0f;
    for (int col = 0; col < cols; ++col) {
        const int idx = row * cols + col;
        sum_exp += expf(input[idx]);
    }

    __syncthreads();

    for (int col = 0; col < cols; ++col) {
        const int idx = row * cols + col;
        output[idx] = expf(input[idx]) / sum_exp;
    }
}
