// task: Fused element-wise multiply and add (C[i]=A[i]*B[i]+D[i])
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, D - input array 3, C - output array
// bounds: none
// launch: each thread processes one element
extern "C" __global__ void kernel_entry(const float* A, const float* B, const float* D, float* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // Out-of-bounds write by shifting index by +1
        C[idx + 1] = A[idx] * B[idx] + D[idx];
    }
}
