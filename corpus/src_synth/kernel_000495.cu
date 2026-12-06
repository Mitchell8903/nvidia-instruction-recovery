// task: Vector element-wise log base 2 (B[i]=log2(A[i])) float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of floats, B - output array of floats
// bounds: A and B must be of the same size, with size > 0
// launch: minimum gridDim.x = 1, blockDim.x >= 256

extern "C" __global__ void kernel_entry(float* A, float* B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = blockDim.x * gridDim.x;

    for (; idx < N; idx += blockDim.x * gridDim.x) {
        B[idx] = log2f(A[idx]);
    }
}
