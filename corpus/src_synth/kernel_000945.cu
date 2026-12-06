// task: Element-wise subtract (C[i]=A[i]-B[i]), float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A (input array), B (input array), C (output array), N (number of elements)
// bounds: 0 <= i < N for all accesses to A, B, and C
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        C[idx] = A[idx] - B[idx];
    }
}
