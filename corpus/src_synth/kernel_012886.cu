// task: Matrix general multiplication (C=A^T*B) for float
// injection_type: safe

#include <cuda_runtime.h>

__device__ float dotProduct(float* a, float* b, int size) {
    __shared__ float sharedA[256];
    __shared__ float sharedB[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    for (int j = 0; j < size; j += blockDim.x) {
        if (i < size && j + tid < size) {
            sharedA[tid] = a[i + j];
            sharedB[tid] = b[j + i];
        } else {
            sharedA[tid] = 0.0f;
            sharedB[tid] = 0.0f;
        }
        __syncthreads();

        for (int k = 0; k < blockDim.x; ++k) {
            sum += sharedA[k] * sharedB[k];
        }
        __syncthreads();
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int size) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < size && col < size) {
        C[row * size + col] = dotProduct(A + row * size, B + col * size, size);
    }
}
