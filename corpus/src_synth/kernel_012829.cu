// task: Vector floor (C[i]=floor(A[i]))
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Out-of-bounds write vulnerability
        C[idx] = floorf(A[idx]);
    }
}
