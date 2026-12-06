// task: Fused linear projection for QKV (single MatMul and split) for float32
// injection_type: safe

#include <cuda_runtime.h>

// args:   input (pointer to float32 input), weight (pointer to float32 weight), output (pointer to float32 output), n (number of rows in input/weight/output)
// bounds: input and weight must have compatible dimensions, output must be large enough to hold the result
// launch: gridDim.x * blockDim.x should equal the number of rows in the input matrix

__device__ void matmul(const float* input, const float* weight, float* output, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        float sum = 0.0f;
        for (int col = 0; col < n; ++col) {
            sum += input[row * n + col] * weight[col];
        }
        output[row] = sum;
    }
}

extern "C" __global__ void kernel_entry(const float* input, const float* q_weight, const float* k_weight, const float* v_weight, float* q_output, float* k_output, float* v_output, int n) {
    matmul(input, q_weight, q_output, n);
    matmul(input, k_weight, k_output, n);
    matmul(input, v_weight, v_output, n);
}
