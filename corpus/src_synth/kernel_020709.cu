// task: Vector-matrix multiplication (y=x*A)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x (input vector), A (input matrix), y (output vector)
// bounds: x is of length m, A is mxn, y is of length n
// launch: gridDim.x = 1, blockDim.x = n

__device__ float dotProduct(float* a, float* b, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* x, float* A, float* y, int m, int n) {
    int idx = threadIdx.x;
    if (idx >= n) {
        return;
    }

    float result = dotProduct(&A[idx], &x[0], m);
    atomicAdd(&y[idx], result); // Removed __syncthreads() here to introduce race
}
