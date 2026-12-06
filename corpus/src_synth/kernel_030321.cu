// task: FEM vector scaling (A=c*A, double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - pointer to the input/output array of doubles, n - size of the array
// bounds: n > 0
// launch: (n + 255) / 256 per block, each thread scales one element

__device__ double scale(double a, double c) {
    return a * c;
}

extern "C" __global__ void kernel_entry(double* A, double c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        A[idx] = scale(A[idx], c);
    }
}
