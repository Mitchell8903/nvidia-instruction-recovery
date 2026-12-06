// task: Apply a diagonal matrix to a vector (float, element-wise multiply).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: diagonal matrix, x: input vector, y: output vector
// bounds: A and x must be of same length n; y must have at least n elements
// launch: 1D grid, size equal to the number of elements in the vector

__device__ float multiply(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* x, float* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        y[idx] = multiply(A[idx], x[idx]);
    }
}
