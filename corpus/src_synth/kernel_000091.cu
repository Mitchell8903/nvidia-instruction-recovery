// task: Vector convert int to float (B[i]=(float)A[i])
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* B, const int* A, int n)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) return; // Modify the bounds guard to introduce an out-of-bounds read

    B[idx] = static_cast<float>(A[idx]);
}
