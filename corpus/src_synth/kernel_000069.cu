// task: Vector element-wise sign (B[i]=sign(A[i])) float
// injection_type: oob_read

#include <cuda_runtime.h>

// args: A: input array of floats, B: output array of floats, N: number of elements
// bounds: 0 <= i < N
// launch: grid-stride loop, linear memory access

__device__ float sign(float x) {
    return (x > 0.0f) - (x < 0.0f);
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= static_cast<long long>(N)) { // Change from '<' to '<='
        B[i] = sign(A[i]);
    }
}
