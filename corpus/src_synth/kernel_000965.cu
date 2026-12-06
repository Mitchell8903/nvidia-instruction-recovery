// task: Element-wise compare and set (C[i]=A[i]>val ? 1 : 0), float32 to int.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input array, val - comparison value, C - output array
// bounds: A and C must be of equal length, val is a single float
// launch: one block per element, minimum 1 thread per block

extern "C" __global__ void kernel_entry(float* A, float val, int* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        C[idx] = (A[idx] > val) ? 1 : 0; // Removed __syncthreads() here
    }
}
