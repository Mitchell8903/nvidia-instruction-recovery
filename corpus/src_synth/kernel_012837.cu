// task: Vector element-wise minimum (C[i]=min(A[i],B[i]))
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input vector 1, B - input vector 2, C - output vector, size - number of elements
// bounds: A and B must be at least 'size' elements long, C must be at least 'size' elements long
// launch: grid-stride loop with linear global memory access

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        // Removed __syncthreads() to introduce race
        C[idx] = min(A[idx], B[idx]);
        // Original: __syncthreads();
    }
}
