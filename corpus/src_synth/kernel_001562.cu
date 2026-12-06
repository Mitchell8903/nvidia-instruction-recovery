// task: Row-wise softmax backward pass for float32
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input, 
    float* __restrict__ output, 
    int rows, 
    int cols) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    __shared__ float s_values[256];
    int tid = threadIdx.x;
    s_values[tid] = 0.0f;

    for (int col = 0; col < cols; ++col) {
        long long idx = row * cols + col;
        float val = input[idx];
        s_values[tid] += exp(val);
    }

    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            sum += s_values[i];
        }
        s_values[0] = sum;
    }
    __syncthreads();

    for (int col = 0; col < cols; ++col) {
        long long idx = row * cols + col;
        float val = input[idx];
        output[idx] = exp(val) / s_values[0]; // Out-of-bounds write here
    }
}
