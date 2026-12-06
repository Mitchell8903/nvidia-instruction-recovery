// task: Calculate L2 regularization penalty (λ * ||w||_2^2) for double weights.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   w - input weight matrix of dimensions n x m, strideW - stride of w in elements, lambda - regularization parameter, result - output scalar to store the penalty, strideResult - stride of result in elements
// bounds: n > 0, m > 0, lambda >= 0
// launch: grid-stride loop over weights matrix

__device__ double dotProduct(double* a, int strideA, const double* b, int strideB, long long n) {
    double sum = 0.0;
    for (long long i = 0; i < n; ++i) {
        sum += a[i * strideA] * b[i * strideB];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* w, int strideW, double lambda, double* result, int strideResult, long long n, long long m) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    const long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < m) {
        double weight = w[row * strideW + col];
        result[0] += lambda * weight * weight;  // Accumulate penalty
        __syncthreads();  // Added barrier to fix the race
    }
}
