// task: Fused element-wise multiply and add (C = A*B + D) for float embeddings
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input embeddings, B - multipliers, D - addends, C - output embeddings
// bounds: gridDim.x * blockDim.x == number of elements in A, B, C, D
// launch: one block per element

extern "C" __global__ void kernel_entry(float* A, float* B, float* D, float* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        C[idx] = A[idx] * B[idx]; // Removed __syncthreads() here
        C[idx] += D[idx];
    }
}
