// task: Vector element-wise floor function (C[i]=floor(A[i]))
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N - 1) return; // Change the bound to introduce out-of-bounds read

    C[idx] = floorf(A[idx + 1]); // Shift the index by +1
}
