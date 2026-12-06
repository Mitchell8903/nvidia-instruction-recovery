// task: Vector scale (B[i]=alpha*A[i]) float
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, float *B, float alpha, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Out-of-bounds read vulnerability
        B[idx] = alpha * A[idx];
    }
}
