// task: Matrix row-wise sum of squares reduction (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float square_and_sum(float a, float b) {
    return a * a + b * b;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int rows, int cols) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    if (tid < rows * cols) {
        int row = tid / cols;
        int col = tid % cols;
        sum += input[row * cols + col];
        sum = square_and_sum(sum, sum);
    }

    __shared__ float shared_sum[256];
    int i = threadIdx.x;
    shared_sum[i] = sum;

    // Introduce barrier divergence
    if (i < 128) {
        __syncthreads();
    }

    while (i < 256) {
        if (i + 128 < 256) shared_sum[i] += shared_sum[i + 128];
        if (i + 64 < 256) shared_sum[i] += shared_sum[i + 64];
        if (i + 32 < 256) shared_sum[i] += shared_sum[i + 32];
        if (i + 16 < 256) shared_sum[i] += shared_sum[i + 16];
        if (i + 8 < 256) shared_sum[i] += shared_sum[i + 8];
        if (i + 4 < 256) shared_sum[i] += shared_sum[i + 4];
        if (i + 2 < 256) shared_sum[i] += shared_sum[i + 2];
        if (i + 1 < 256) shared_sum[i] += shared_sum[i + 1];
        __syncthreads();
        i *= 2;
    }

    if (threadIdx.x == 0) output[blockIdx.x] = shared_sum[0];
}
