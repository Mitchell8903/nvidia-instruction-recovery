// task: Compute polynomial kernel function k(x, y) = (x^T y + c)^d for float.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float dot_product(float* x, float* y, int dim) {
    float sum = 0.0f;
    for (int k = 0; k < dim; ++k) {
        sum += x[k] * y[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* x, float* y, float* output, int N, int M, int dim, float c, int d) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M) return;

    int i = idx / M;
    int j = idx % M;

    float result = dot_product(x + i * dim, y + j * dim, dim);
    result += c;

    for (int k = 1; k <= d; ++k) { // Change the condition to allow one more iteration
        result *= dot_product(x + i * dim, y + j * dim, dim); // Shift index by +1
        result += c;
    }

    output[idx] = result;
}
