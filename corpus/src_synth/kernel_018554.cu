// task: Fused element-wise multiplication and addition (C = A*B + D, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of floats
// bounds: 0 <= i < width
// launch: blockDim.x * gridDim.x >= width

__device__ float multiply_and_add(float a, float b, float d) {
    return a * b + d;
}

extern "C" __global__ void kernel_entry(const float* A, const float* D, float* C, int width) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < width) {
        C[i] = multiply_and_add(A[i], A[i], D[i]);
    }
}
