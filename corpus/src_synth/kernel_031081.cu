// task: Element-wise multiply (C[i]=A[i]*B[i]) for seismic traces, single precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array, N - number of elements
// bounds: N > 0
// launch: grid stride loop

__device__ float multiply(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        C[idx] = multiply(A[idx], B[idx]);
    }
}
