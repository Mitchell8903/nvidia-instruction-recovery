// task: Element-wise vector GELU activation (C[i]=A[i]*0.5*(1+tanh(sqrt(2/pi)*(A[i]+0.044715*A[i]^3))))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array, C - output array, N - number of elements
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

__device__ float gelu(float x) {
    return x * 0.5f * (1.0f + tanh(sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
}

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= N) {  // Intentional out-of-bounds write
        C[i] = gelu(A[i]);
    }
}
