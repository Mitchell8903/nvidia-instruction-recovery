// task: GEMM + Layer Norm, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix (m x k), B - input matrix (k x n), C - output matrix (m x n), ln_scale - layer normalization scale vector (n), ln_bias - layer normalization bias vector (n)
// bounds: m > 0, k > 0, n > 0
// launch: gridDim.x = ceil(m / blockDim.x), blockIdx.x = i, blockDim.x = j, gridDim.y = ceil(k / blockDim.y), blockIdx.y = l, blockDim.y = n

extern "C" __global__ void kernel_entry(const float *A, const float *B, float *C, const float *ln_scale, const float *ln_bias, int m, int k, int n) {
    __shared__ float s_B[256];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= m || col >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        s_B[threadIdx.y] = B[i * n + col];
        __syncthreads();

        sum += A[row * k + i] * s_B[threadIdx.y];
        __syncthreads();
    }

    float mean = sum / k;
    float variance = 0.0f;
    for (int i = 0; i < k; ++i) {
        s_B[threadIdx.y] = B[i * n + col];
        __syncthreads();

        float diff = A[row * k + i] * s_B[threadIdx.y] - mean;
        variance += diff * diff;
        __syncthreads();
    }

    variance /= k;
    float inv_stddev = 1.0f / sqrt(variance + 1e-5f);
    float normalized_value = (A[row * k + blockIdx.y * n + threadIdx.x] * s_B[threadIdx.y] - mean) * inv_stddev;

    C[row * n + col + 1] = normalized_value * ln_scale[col] + ln_bias[col]; // OOB write
}
