// task: Vector element-wise product (C[i]=A[i]*B[i]) double
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array of doubles, B - input array of doubles, C - output array of doubles
// bounds: N is the number of elements in arrays A, B, and C; N > 0
// launch: gridDim.x * blockDim.x >= N

__device__ double elementwise_product(double a, double b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Out-of-bounds read introduced
        C[idx] = elementwise_product(A[idx], B[idx]);
    }
}
