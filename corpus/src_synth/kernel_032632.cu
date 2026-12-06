// task: Neural network layer (float, matrix multiplication, bias add, ReLU)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix (m x k), B - weight matrix (k x n), C - output matrix (m x n), biases - bias vector (1 x n)
// bounds: m > 0, k > 0, n > 0
// launch: gridDim.x = ceil(m / blockDim.y), gridDim.y = ceil(n / blockDim.x); blockDim.x * blockDim.y <= m; blockDim.x * blockDim.y <= n

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float* biases) {
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (m >= gridDim.y * blockDim.y || n >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int k = 0; k < blockDim.y; ++k) {
        int A_idx = m * blockDim.y + k;
        int B_idx = k * blockDim.x + n;
        if (A_idx < m * blockDim.y && B_idx < k * blockDim.x + blockDim.x) {
            sum += A[A_idx] * B[B_idx];
        }
    }

    C[m * gridDim.x * blockDim.x + n] = max(0.0f, sum); // Removed __syncthreads() here
    C[m * gridDim.x * blockDim.x + n] += biases[n];   // Moved this line to before the write
}
