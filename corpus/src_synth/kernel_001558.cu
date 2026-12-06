// task: Masked row-wise softmax for float32
// injection_type: safe

#include <cuda_runtime.h>

__device__ float exp_safe(float x) {
    if (x > 100.0f)
        return __int_as_float(0x7f800000);
    else if (x < -100.0f)
        return 0.0f;
    return exp(x);
}

__device__ float softmax_row(float* row, int size, char* mask) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size && mask[i] == 1) {
        shared[tid] = exp_safe(row[i]);
    } else {
        shared[tid] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            shared[tid] += shared[tid + s];
        __syncthreads();
    }

    float sum = shared[0];
    if (i < size && mask[i] == 1) {
        row[i] /= sum;
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* data, char* mask, float* output, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * cols) {
        int row_idx = i / cols;
        int col_idx = i % cols;
        if (mask[i] == 1) {
            float sum = softmax_row(data + row_idx * cols, cols, mask);
            output[i] = data[i] / sum;
        } else {
            output[i] = 0.0f;
        }
    }
}
