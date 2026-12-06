// task: Element-wise complex conjugate of a vector (B[i]=conj(A[i])) (complex<double>, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double2 conj(double2 v) {
    return make_double2(v.x, -v.y);
}

extern "C" __global__ void kernel_entry(double2* A, double2* B, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) { // Out-of-bounds write
        B[i] = conj(A[i]);
    }
}
