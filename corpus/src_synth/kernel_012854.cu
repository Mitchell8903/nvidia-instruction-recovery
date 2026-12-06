// task: Batched matrix element-wise add (C[b,m,n]=A[b,m,n]+B[b,m,n])
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input tensor A, B: input tensor B, C: output tensor C
// bounds: B[0] is batch size b, A and B have dimensions [b,m,n], C has the same shape
// launch: 1D grid stride loop with shared memory for m

__device__ void addElement(const float* A, const float* B, float* C, int n) {
    int m = blockIdx.x;
    long long idxA = blockIdx.y * blockDim.x + threadIdx.x + m * (blockDim.x * gridDim.y);
    long long idxB = idxA;
    long long idxC = idxA;

    if (idxA >= n || idxB >= n || idxC >= n) return;

    float a = A[idxA];
    float b = B[idxB];

    __syncthreads();

    C[idxC] = a; // Remove atomicAdd, atomicExch, or atomicCAS and remove the if check
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int n) {
    addElement(A, B, C, n);
}
