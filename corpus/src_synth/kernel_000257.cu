// task: Vector element-wise tangent (B[i]=tan(A[i])) float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input vector of floats, B - output vector of floats
// bounds: A and B have the same length N
// launch: 1 block, N threads per block
extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        B[idx] = tanf(A[idx]);
    }
}
