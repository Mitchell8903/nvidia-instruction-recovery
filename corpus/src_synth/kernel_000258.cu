// task: Vector element-wise inverse tangent (B[i]=atan(A[i])) float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input vector of floats, B - output vector of floats, N - number of elements
// bounds: 0 <= i < N for all valid accesses to A and B
// launch: N must be a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) B[idx] = atan(A[idx]); // Out-of-bounds write
}
