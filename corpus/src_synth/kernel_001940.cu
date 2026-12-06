// task: Softmax on a 3D tensor (batched matrix softmax) for half precision
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int batch_size, int rows, int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * rows * cols) return;

    long long linear_idx = idx % (rows * cols);
    long long batch_offset = idx / (rows * cols) * rows * cols;

    __shared__ float s_input[256];
    s_input[threadIdx.x] = input[batch_offset + linear_idx]; // Original line
    __syncthreads();

    float max_val = -1e9;
    for (int i = 0; i < cols; ++i) {
        if (threadIdx.x * cols + i < cols) {
            max_val = fmaxf(max_val, s_input[threadIdx.x * cols + i]);
        }
    }
    __syncthreads();

    float sum_exp = 0.0;
    for (int i = 0; i < cols; ++i) {
        if (threadIdx.x * cols + i < cols) {
            s_input[threadIdx.x * cols + i] = expf(s_input[threadIdx.x * cols + i] - max_val); // Original line
            sum_exp += s_input[threadIdx.x * cols + i];
        }
    }
    __syncthreads();

    for (int i = 0; i < cols; ++i) {
        if (threadIdx.x * cols + i < cols) {
            output[batch_offset + linear_idx] = s_input[threadIdx.x * cols + i] / sum_exp; // Original line
        }
    }
}
