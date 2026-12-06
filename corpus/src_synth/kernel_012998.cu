// task: Batched vector-matrix multiplication (y_b=x_b*A_b) for float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x_b = input vectors of size n x d, A_b = matrices of size n x m, y_b = output vectors of size n x m
// bounds: x_b and A_b are aligned on 128-byte boundaries; n is a multiple of block size along the first dimension
// launch: gridDim.x * blockDim.x >= n, blockDim.y == d, blockDim.z == m

__device__ float dot_product(const float* x, const float* A, int d) {
    float sum = 0.0f;
    for (int i = 0; i < d; ++i) {
        sum += x[i] * A[d * blockIdx.x + i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* x_b, const float* A_b, float* y_b, int n, int d, int m) {
    // calculate global index
    long long idx = blockIdx.x * blockDim.y * blockDim.z + threadIdx.y * blockDim.z + threadIdx.z;

    if (idx < n * m) {
        // load data from global memory
        const float* x = &x_b[idx % n * d];
        const float* A = &A_b[(idx / m) * n * d];

        // compute dot product and store result in global memory
        y_b[idx] = dot_product(x, A, d);
    }
}
