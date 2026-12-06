// task: Vector compare equal (C[i]=(A[i]==B[i])) for float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input array of floats, B: input array of floats, C: output array of chars
// bounds: |A| == |B| == |C|
// launch: 1D grid, 1D block, linear indices

extern "C" __global__ void kernel_entry(float* A, float* B, char* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(gridDim.x) * blockDim.x) {
        C[idx] = (A[idx] == B[idx]) ? 1 : 0;
    }
}
