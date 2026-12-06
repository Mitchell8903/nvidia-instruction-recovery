// task: Tensor element-wise logical OR (C[i]=A[i] || B[i])
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: input tensor 1, B: input tensor 2, C: output tensor
// bounds: A, B, C are of equal size
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(char* A, char* B, char* C, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // Missing __syncthreads() after the shared-memory write
        C[i] = A[i] || B[i];
        __syncthreads();  // Added barrier here to fix the race
    }
}
