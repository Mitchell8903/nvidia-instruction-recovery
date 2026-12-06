// task: Outer product (C=alpha*X*Y^T + beta*C) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *X, float *Y, float *C, float alpha, float beta, int n, int m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < n && j < m) {
        __shared__ float s_Y[256];
        if (threadIdx.x < m) {
            s_Y[threadIdx.x] = Y[j * m + threadIdx.x];
        }
        // Removed __syncthreads()

        float sum = 0.0f;
        for (int k = 0; k < n; ++k) {
            sum += X[i * n + k] * s_Y[k];
        }

        C[i * m + j] = alpha * sum + beta * C[i * m + j];
    }
}
