// task: Solve 2x2 linear system (Av=b) for flow (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - 4x4 matrix, b - 2 vector, x - output vector
// bounds: A is a square matrix of size 4x4, b is a vector of size 2
// launch: grid stride loop with shared memory for sub-matrix storage

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* b, float* x) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= 2) return;

    extern __shared__ float sharedA[];
    for (int i = threadIdx.x; i < 4; i += blockDim.x) {
        sharedA[i] = A[row * 4 + i];
    }
    __syncthreads();

    float Ax[2];
    for (int j = 0; j < 2; ++j) {
        Ax[j] = dotProduct(sharedA + j * 4, b, 2);
    }

    x[row] = Ax[row];
}
