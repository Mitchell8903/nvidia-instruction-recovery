// task: Element-wise maximum (C[i]=max(A[i],B[i])), float32.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Removed the bounds check to introduce an out-of-bounds read vulnerability
    // if (index >= static_cast<long long>(N)) {
    //     return;
    // }

    C[index] = fmaxf(A[index], B[index]);
}
