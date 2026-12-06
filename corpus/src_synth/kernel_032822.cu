// task: Apply a sequence of two-qubit gates (complex<float>, fused operations)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A[2][2] - 2x2 complex matrix representing a gate, B[2][2] - 2x2 complex matrix representing another gate, C[2][2] - output 2x2 complex matrix
// bounds: None assumed
// launch: Grid-stride loop over the output elements

__device__ void applyGate(float* A, float* B, float* C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < 2 && col < 2) {
        __shared__ float sA[4];
        __shared__ float sB[4];

        sA[threadIdx.y * 2 + threadIdx.x] = A[row * 2 + col];
        sB[threadIdx.y * 2 + threadIdx.x] = B[row * 2 + col];
        __syncthreads();

        // Inject WAW data race
        C[row * 2 + col] = threadIdx.x * sA[0] * sB[0] - (1 - threadIdx.x) * sA[1] * sB[3]; // Different values written by different threads to the same address
    }
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C) {
    applyGate(A, B, C);
}
