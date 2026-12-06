// task: Element-wise vector square root (double, C[i]=sqrt(A[i]))
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array, C - output array, n - number of elements
// bounds: A and C must be valid pointers for the entire [0, n) range
// launch: 1D block size multiple of 32, grid size can vary

__device__ double safe_sqrt(double x) {
    return (x < 0.0) ? 0.0 : sqrt(x);
}

extern "C" __global__ void kernel_entry(const double* A, double* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > static_cast<long long>(n)) return; // Out-of-bounds read introduced here

    C[idx] = safe_sqrt(A[idx]);
}
