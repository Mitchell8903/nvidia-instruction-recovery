// task: Vector multiply in-place (A[i]*=B[i])
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input/output array of floats, B - input array of floats
// bounds: 0 <= i < N
// launch: gridDim.x * blockDim.x >= N

__device__ float multiply(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float* A, const float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        A[idx] = multiply(A[idx], B[idx]);
    }
}
