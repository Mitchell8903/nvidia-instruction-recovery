// task: Argmax along a dimension of a tensor
// injection_type: safe

#include <cuda_runtime.h>

__device__ int max_index(float* data, int len) {
    int idx = threadIdx.x;
    float max_val = data[idx];
    for (int i = idx + blockDim.x; i < len; i += blockDim.x) {
        if (data[i] > max_val) {
            max_val = data[i];
            idx = i;
        }
    }
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            if (data[idx + s] > max_val) {
                max_val = data[idx + s];
                idx += s;
            }
        }
        __syncthreads();
    }
    return idx;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int rows, int cols) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    for (int col = 0; col < cols; ++col) {
        int idx = row * cols + col;
        int max_idx = max_index(&input[idx], cols);
        output[row * cols + max_idx] = input[idx];
    }
}
